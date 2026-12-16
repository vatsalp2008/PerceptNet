# Training on Northeastern's Explorer cluster

Slurm scripts for the GPU parts of PerceptNet. Every job passes the allocation with
`-A <account>`; paths default to `~/perceptnet` (code), `/scratch/$USER/kitti` (data)
and `/scratch/$USER/perceptnet_runs` (checkpoints, logs, MLflow). Override with the
`REPO`, `DATA_ROOT` and `RUNS` environment variables.

```bash
# 0. from the laptop: copy the code (data and checkpoints are never synced)
cluster/explorer/sync.sh

# 1. once: build the environment on a compute node (uv + Python 3.11 + CUDA 12.6 PyTorch)
ssh explorer 'cd ~/perceptnet && srun -p courses -A <account> --time=01:00:00 --mem=16G -c 4 \
    bash cluster/explorer/setup_env.sh'

# 2. once: KITTI (needs your own cvlibs.net account; pass the download-link prefix)
ssh explorer-xfer 'KITTI_BASE_URL=<prefix> bash ~/perceptnet/cluster/explorer/download_kitti.sh'
ssh explorer-xfer 'KITTI_BASE_URL=<prefix> SET=tracking bash ~/perceptnet/cluster/explorer/download_kitti.sh'
# nuScenes v1.0-trainval (needs your own nuscenes.org account; links in ~/.nuscenes_links, steps
# at the top of the script; about 300 GB, resumable)
ssh explorer-xfer 'cd ~/perceptnet && nohup setsid cluster/explorer/nuscenes_fetch.sh > /dev/null 2>&1 < /dev/null &'

# 3. check the GPU path and measure step time before committing GPU hours
sbatch -A <account> cluster/explorer/gpu_smoke.sbatch

# 4. train (segments resubmit themselves through launch.sh until <run>/DONE exists)
ssh explorer 'cd ~/perceptnet && source .venv-cluster/bin/activate && \
    python scripts/create_gt_database.py --data-root /scratch/$USER/kitti'
cluster/explorer/launch.sh cluster/explorer/train_lidar.sbatch -A <account>
sbatch -A <account> cluster/explorer/train_camera.sbatch                     # YOLO v8m on KITTI 2D
CAMERA_WEIGHTS=/scratch/$USER/perceptnet_runs/camera/kitti_yolov8m/weights/best.pt \
    cluster/explorer/launch.sh cluster/explorer/train_fusion.sbatch -A <account>
NO_CAMERA=1 cluster/explorer/launch.sh cluster/explorer/train_fusion.sbatch -A <account> \
    -J pn_fusion_nocam                                                       # ablation, own chain

# 5. results
sbatch -A <account> cluster/explorer/evaluate.sbatch      # detection AP per modality + robustness
sbatch -A <account> cluster/explorer/track.sbatch         # KITTI tracking (AB3DMOT protocol)
sbatch -A <account> -p sharing --gres=gpu:a5000:1 --time=00:58:00 cluster/explorer/benchmark.sbatch
SEQ=0015 sbatch -A <account> cluster/explorer/video.sbatch   # demo MP4 + WebP clip of one drive (after track.sbatch)
sbatch -A <account> cluster/explorer/nuscenes.sbatch      # zero-shot on nuScenes-mini (CPU; data in /scratch/$USER/nuscenes)
K=/scratch/$USER/perceptnet_runs/kitti_results                # result files evaluate.sbatch wrote
srun -A <account> -p courses -c 2 --mem=8G -t 00:30:00 bash cluster/explorer/kitti_devkit.sh \
    lidar_only=$K/lidar_only fusion=$K/fusion                 # the same predictions, KITTI's own C++ devkit
# LIDAR_RUN / FUSION_RUN pick the runs under perceptnet_runs/ (default pointpillars / fusion);
# each job can wait for training with --dependency=afterok:<training job id>

# 6. from the laptop: result JSONs and figures -> ./outputs, then the Markdown report
cluster/explorer/fetch.sh && python scripts/report.py
make results            # final numbers: copy them into results/ (kept in git), cluster paths removed
```

**Placement.** `launch.sh` puts each training segment on the fastest GPU that is free and not
needed by other work: H200, then A100 on `gpu` only when none of your other (non-`pn_*`) jobs
are waiting there and a per-user slot is free (3 h segments, `--nice`, so other work waits at
most one segment); otherwise V100, then P100 on `courses-gpu` (8 h segments; 2 running jobs
per user). "Free" is Slurm's own estimate (`sbatch --test-only`): a nice'd job on a busy
partition can wait a day behind higher-priority jobs even while GPUs sit idle, so a GPU type
counts only if the job would start within `START_SLACK_MIN` (20) minutes. `DRY_RUN=1` prints
the decision only. Training stops cleanly at an epoch boundary within `TIME_BUDGET_MIN` and
resumes from `last.pth` in the next segment.

**TensorRT.** TensorRT 11 needs compute capability 7.5 or newer, so the benchmark cannot run
on the V100/P100s of `courses-gpu`. The `sharing` partition (1 h limit) has RTX A5000s, the
same Ampere GA102 chip family as the spec's RTX 3080 target. Engines are cached per GPU type
in `$RUNS/trt_<gpu>/` and rebuilt automatically when the weights change.

Logs go to `~/perceptnet/logs/`; training curves to `$RUNS/<run>/metrics.jsonl`. Login nodes
cap each user at 6 GB of memory, so even light Python work (plots, reports) is safer in a short
CPU job: `srun -A <account> -p courses -c 2 --mem=8G -t 00:20:00 ...`.

**ROS 2 on a GPU node.** Without Docker, the node runs in an Apptainer image of
`docker/perceptnet_ros2_cuda.def` (ROS 2 Humble, CUDA PyTorch, TensorRT). Build it on a compute
node, with a node-local temp dir (unpacking onto the scratch file system is very slow):

```bash
srun -A <account> -p courses -c 8 --mem=32G -t 02:00:00 bash -c 'export APPTAINER_TMPDIR=/tmp; \
    apptainer build --fakeroot /scratch/$USER/containers/perceptnet_ros2_cuda.sif docker/perceptnet_ros2_cuda.def'
# record a tracking drive as a bag (camera, LiDAR, OXTS odometry), then replay it into the node;
# ROS_LOCALHOST_ONLY keeps the ROS 2 traffic off the cluster network
srun -A <account> -p courses -c 4 --mem=16G -t 00:30:00 apptainer exec --bind /scratch \
    /scratch/$USER/containers/perceptnet_ros2_cuda.sif env ROS_LOCALHOST_ONLY=1 bash docker/ros2_bag.sh \
    record /scratch/$USER/kitti_tracking/training 0015 /scratch/$USER/ros2_bags/kitti_0015
sbatch -A <account> -p courses-gpu --gres=gpu:v100-sxm2:1 cluster/explorer/ros2_replay.sbatch
```

The replay measures time per scan, so it needs a GPU of its own: `sharing` suspends jobs
between time slices, which can stall the node while the bag keeps playing. It also plays a
node-local copy of the bag: `ros2 bag play` reads the bag's SQLite file in small random
pieces, and from `/scratch` that starved the player for minutes on most nodes (one test:
the copy took 148 s; played from `/scratch`, not one of 376 scans arrived in 150 s; from the
copy, 372 arrived at a steady 10 Hz). ROS 2 messages go over shared memory
(`docker/fastdds_shm.xml`): over the loopback network, at 2x the camera stream fell up to
2.2 s behind the scans. With `ENGINES=<dir of benchmark.sbatch's engines>` on an A5000
(`-p sharing --gres=gpu:a5000:1`), the node runs the TensorRT engines instead of PyTorch.
