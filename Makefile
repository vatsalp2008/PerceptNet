.DEFAULT_GOAL := help
VENV ?= .venv
PY := $(VENV)/bin/python
PIP := $(VENV)/bin/pip
KITTI := data/kitti/training

help: ## show this help
	@grep -E '^[a-zA-Z_-]+:.*?## .*$$' $(MAKEFILE_LIST) | \
		awk 'BEGIN{FS=":.*?## "}{printf "  \033[36m%-20s\033[0m %s\n", $$1, $$2}'

setup: ## create venv (py3.11), install package, check dataset
	python3.11 -m venv $(VENV) || python3 -m venv $(VENV)
	$(PIP) install --upgrade pip
	$(PIP) install -e ".[dev]"
	$(MAKE) data

data: ## verify KITTI layout; print manual download steps if absent (KITTI needs an account)
	@if [ -d "$(KITTI)/velodyne" ] && [ -d "$(KITTI)/image_2" ] && [ -d "$(KITTI)/calib" ] && [ -d "$(KITTI)/label_2" ]; then \
		echo "KITTI found under $(KITTI):"; \
		echo "  velodyne: $$(ls $(KITTI)/velodyne | wc -l | tr -d ' ') files"; \
		echo "  image_2:  $$(ls $(KITTI)/image_2 | wc -l | tr -d ' ') files"; \
	else \
		echo "KITTI not found under $(KITTI)."; \
		echo "KITTI requires a free account, so it cannot be auto-downloaded:"; \
		echo "  1. Register at https://www.cvlibs.net/datasets/kitti/eval_object.php?obj_benchmark=3d"; \
		echo "  2. Download: left color (image_2), Velodyne (velodyne), calib, training labels (label_2)"; \
		echo "  3. Unzip into data/kitti/training/{image_2,velodyne,calib,label_2} (+ testing/)"; \
		echo "  (tests/fixtures/mini_kitti lets the test suite run with no download.)"; \
		exit 1; \
	fi

test: ## run the CPU test suite (excludes gpu/ros/network)
	$(PY) -m pytest

test-all: ## run ALL tests incl. gpu/ros/network (cloud box)
	$(PY) -m pytest -m ""

test-network: ## run network-gated tests (downloads YOLO weights)
	$(PY) -m pytest -m network

# scoring val is logged (ADR-009); from make it is a final evaluation of the checkpoints given
REASON ?= make: evaluate the given checkpoints
VAL_USE = --final --reason "$(REASON)"
LIDAR_CKPT ?= checkpoints/pointpillars/pointpillars.pth
FUSION_CKPT ?= checkpoints/fusion/fusion_head.pth
ENGINE_DIR ?= outputs/trt
# a target that needs a trained model says how to get one instead of failing deep inside Python
need = @test -f $(1) || { echo "$(1) not found: run 'make weights' for the released models (or train your own)"; exit 1; }

weights: ## download the released weights into checkpoints/, SHA-256 verified (licenses: docs/MODEL_CARD.md)
	$(PY) scripts/download_weights.py

plugins: ## build PerceptNet's TensorRT plugin library (needs nvcc; build/trt_plugins/, plan P3)
	PYTHON=$(PY) csrc/trt_plugins/build.sh

engines: ## build TensorRT engines for the checkpoints in ENGINE_DIR (CUDA + TensorRT; specific to this GPU)
	$(call need,$(LIDAR_CKPT))
	$(PY) scripts/build_engines.py --lidar-checkpoint $(LIDAR_CKPT) \
		--fusion-checkpoint "$(if $(wildcard $(FUSION_CKPT)),$(FUSION_CKPT))" --engine-dir $(ENGINE_DIR)

gt-database: ## build the GT-sampling database (v2) and the road planes from the KITTI train split
	$(PY) scripts/estimate_road_planes.py --data-root data/kitti
	$(PY) scripts/create_gt_database.py --v2

train-lidar: ## train PointPillars on KITTI train split (CUDA); resumes from last.pth
	$(PY) scripts/train_lidar.py --resume auto

train-lidar-smoke: ## 1-step LiDAR training wiring check on the fixture (CPU OK)
	$(PY) scripts/train_lidar.py --smoke

overfit: ## train + evaluate on the 2 fixture frames; must reach ~100 AP (CPU, ~1 min)
	$(PY) scripts/train_lidar.py --fixture --overfit 2 --epochs 150 --eval-every 0 --workers 0

overfit-centerpillar: ## the same check for CenterPillar (ADR-012); must reach ~100 AP (CPU, ~3 min)
	$(PY) scripts/train_lidar.py --config configs/kitti_centerpillar.yaml --fixture --overfit 2 --epochs 150 \
		--eval-every 0 --workers 0

train-camera: ## convert KITTI to YOLO format and fine-tune YOLO v8m (CUDA)
	$(PY) scripts/train_camera.py prepare && $(PY) scripts/train_camera.py train

train-fusion: ## train the ROI fusion head on the trained LiDAR branch (CUDA)
	$(call need,$(LIDAR_CKPT))
	$(PY) scripts/train_fusion.py --lidar-checkpoint $(LIDAR_CKPT) --resume auto

train-fusion-smoke: ## fusion-head training wiring check on the fixture (CPU OK)
	$(PY) scripts/train_fusion.py --smoke

evaluate: ## official KITTI AP on val: lidar_only / fusion / fusion_no_camera
	$(call need,$(LIDAR_CKPT))
	$(PY) scripts/evaluate.py --lidar-checkpoint $(LIDAR_CKPT) $(if $(wildcard $(FUSION_CKPT)),--fusion-checkpoint $(FUSION_CKPT)) $(VAL_USE)

evaluate-nuscenes: ## zero-shot on nuScenes-mini in data/nuscenes: KITTI AP + nuScenes metrics (ADR-008)
	$(call need,$(LIDAR_CKPT))
	$(PY) scripts/evaluate_nuscenes.py --root data/nuscenes --lidar-checkpoint $(LIDAR_CKPT) \
		$(if $(wildcard $(FUSION_CKPT)),--fusion-checkpoint $(FUSION_CKPT)) --out outputs/eval/nuscenes_zero_shot.json

evaluate-smoke: ## run the evaluation harness on the fixture (CPU OK)
	$(PY) scripts/evaluate.py --smoke

benchmark: ## latency + AP: PyTorch CPU/GPU vs TensorRT FP32/FP16/INT8 (TensorRT needs sm_75+)
	$(PY) scripts/benchmark.py $(if $(wildcard $(LIDAR_CKPT)),--lidar-checkpoint $(LIDAR_CKPT) --data-root data/kitti)

plot: ## training curves (loss + val AP) from the LiDAR run's metrics.jsonl
	$(PY) scripts/plot_training.py $(dir $(LIDAR_CKPT))metrics.jsonl --out outputs/plots/lidar_training.png

robustness: ## modality-dropout robustness study on val (needs trained checkpoints)
	$(call need,$(LIDAR_CKPT))
	$(PY) scripts/robustness.py --lidar-checkpoint $(LIDAR_CKPT) $(if $(wildcard $(FUSION_CKPT)),--fusion-checkpoint $(FUSION_CKPT)) $(VAL_USE)

track: ## detector + AB3DMOT on KITTI tracking val sequences (AB3DMOT's KITTI 3D MOT protocol)
	$(call need,$(LIDAR_CKPT))
	$(PY) scripts/track.py --lidar-checkpoint $(LIDAR_CKPT) --save-dir outputs/tracking/lidar/data $(VAL_USE)

track-plot: ## world-frame trajectories of one tracking drive (SEQ=0001): ground truth vs tracker output
	$(PY) scripts/plot_tracks.py --root data/kitti_tracking --seq $(or $(SEQ),0001) --results outputs/tracking/lidar/data \
		$(if $(wildcard outputs/tracking/lidar.json),--summary outputs/tracking/lidar.json)

video: ## tracking drive SEQ (default 0001) as an MP4 + GIF: projected 3D tracks + bird's-eye view (needs ffmpeg)
	$(PY) scripts/render_tracks_video.py --root data/kitti_tracking --seq $(or $(SEQ),0001) \
		--results outputs/tracking/fusion/data --summary outputs/tracking/fusion.json \
		--out outputs/videos/tracks_$(or $(SEQ),0001).mp4 --gif outputs/videos/tracks_$(or $(SEQ),0001).gif

web-scene: ## a tracking drive SEQ (default 0015) as 3D-viewer data in site/data/ (needs DET_CACHE: track.py --det-cache output)
	$(PY) scripts/export_web_scene.py --root data/kitti_tracking --seq $(or $(SEQ),0015) \
		--det-cache $(or $(DET_CACHE),outputs/tracking/runs/det_fusion_v12b_val) --out site/data/$(or $(SEQ),0015)

site-serve: ## serve site/ at http://127.0.0.1:8765 (the 3D viewer is at /viewer/)
	cd site && $(abspath $(PY)) -m http.server 8765 --bind 127.0.0.1

report: ## collect every results JSON under outputs/ into outputs/RESULTS.md
	$(PY) scripts/report.py

results: ## copy the final result JSONs from outputs/ to results/ (kept in git) and write results/RESULTS.md
	$(PY) scripts/collect_results.py

visualize: ## camera + BEV renders: GT vs predictions on val frames (fixture GT if no checkpoint)
	$(PY) scripts/visualize.py $(if $(wildcard $(LIDAR_CKPT)),--data-root data/kitti --split val --frames 0 100 200 300 --lidar-checkpoint $(LIDAR_CKPT))

export-onnx: ## export backbone+head to ONNX and verify vs ONNX Runtime (CPU OK)
	$(PY) scripts/export_onnx.py

build-trt: ## build a TensorRT engine from the ONNX (CUDA box only)
	$(PY) -c "from perceptnet.optimization.build_trt import build_engine; build_engine('outputs/perceptnet_backbone.onnx','outputs/perceptnet.trt','fp16')"

cluster-sync: ## copy the working tree to the cluster (cluster/explorer/sync.sh)
	cluster/explorer/sync.sh

cluster-fetch: ## copy result JSONs and figures from the cluster's outputs/ to ./outputs
	cluster/explorer/fetch.sh

ros2-build: ## build the ROS 2 Humble docker image
	docker build -f docker/Dockerfile.ros2 -t perceptnet:ros2 .

ros2-track: ## ROS 2 tracking demo: replay KITTI tracking drive SEQ (default 0001) with OXTS ego-motion
	docker run --rm -v $(CURDIR):/workspace/perceptnet_src perceptnet:ros2 bash -lc "source /opt/ros/humble/setup.bash && source /workspace/ros2_ws/install/setup.bash && ros2 launch perceptnet/ros2/launch/perceptnet.launch.py player:=true kitti_root:=/workspace/perceptnet_src/data/kitti_tracking/training sequence:=$(or $(SEQ),0001)"

ros2-record: ## record KITTI tracking drive SEQ (default 0001) as a ROS 2 bag in outputs/ros2_bags/
	docker run --rm -v $(CURDIR):/workspace/perceptnet_src perceptnet:ros2 bash docker/ros2_bag.sh record \
		data/kitti_tracking/training $(or $(SEQ),0001) outputs/ros2_bags/kitti_$(or $(SEQ),0001)

ros2-replay: ## replay that bag into the perception node at RATE x (default 1) over shared memory; NODE_ARGS='-p modality:=lidar_only' etc.
	docker run --rm --shm-size=1g -e FASTRTPS_DEFAULT_PROFILES_FILE=/workspace/perceptnet_src/docker/fastdds_shm.xml \
		-v $(CURDIR):/workspace/perceptnet_src perceptnet:ros2 bash docker/ros2_bag.sh replay \
		outputs/ros2_bags/kitti_$(or $(SEQ),0001) data/kitti_tracking/training/calib/$(or $(SEQ),0001).txt \
		$(or $(RATE),1.0) $(NODE_ARGS)

ros2-run: ## run node + KITTI player on the fixture inside the ROS 2 container (released LiDAR model: make weights)
	$(call need,$(LIDAR_CKPT))
	docker run --rm -v $(CURDIR)/checkpoints:/workspace/perceptnet_src/checkpoints:ro perceptnet:ros2 bash -lc \
		"source /opt/ros/humble/setup.bash && source /workspace/ros2_ws/install/setup.bash && ros2 launch perceptnet/ros2/launch/perceptnet.launch.py player:=true modality:=lidar_only"

docker-train: ## build + run training in the CUDA container
	docker compose run --rm train

clean: ## remove caches / build artifacts
	rm -rf .pytest_cache .coverage htmlcov build dist *.egg-info outputs
	find . -type d -name __pycache__ -prune -exec rm -rf {} +

.PHONY: help setup data test test-all test-network weights plugins engines gt-database train-lidar train-lidar-smoke overfit overfit-centerpillar \
	train-camera train-fusion train-fusion-smoke evaluate evaluate-nuscenes evaluate-smoke benchmark robustness track track-plot video report results \
	visualize plot web-scene site-serve export-onnx build-trt cluster-sync cluster-fetch ros2-build ros2-run ros2-track ros2-record ros2-replay docker-train clean
