# ADR-004: TensorRT INT8 strategy + ONNX subgraph boundaries

**Status:** Accepted

## Context
Naive PyTorch inference is too slow for the 10 Hz real-time target. NVIDIA TensorRT gives 3–5× speedups via FP16/INT8, but only ingests a static, supported op set — and some of our pipeline (dynamic point counts, scatter ops) doesn't export cleanly.

## Decision
1. **Keep pillarization/scatter OUTSIDE the ONNX graph.** Export only the dense **BEV pseudo-image → detection-head** subgraph (`perceptnet.optimization.export_onnx.BackboneHead`). Point→pillar grouping stays as Python/CUDA pre-processing. The camera branch exports via Ultralytics' own `yolo export`.
2. **Export camera and LiDAR backbones separately** rather than one mega-graph (the dynamic ROI count between them defeats single-graph export).
3. **Verify every exported subgraph against ONNX Runtime on CPU** before handing it to TensorRT (`verify_onnx`), so op-support breaks surface on the laptop, not the GPU box.
4. **Precision ladder:** FP32 baseline → FP16 (expected ~2× speedup, <1% mAP drop) → INT8 with calibration on a representative set of real BEV pseudo-images. Adopt INT8 only if the Car-Moderate mAP drop stays **< 1%**; otherwise ship FP16. (Since December 2026 every class must stay within 1 AP point; see the last update.)

## Consequences
- **+** Robust, debuggable export; the brittle scatter ops never reach TensorRT.
- **+** CPU ORT parity check is runnable in CI without a GPU.
- **−** Pre/post-processing (pillarization, NMS, decode) is not TensorRT-accelerated — acceptable since the dense backbone dominates latency.
- **−** INT8 calibration data must be curated and stored, and the accuracy/speed trade-off has to be re-measured on the full val split for every new set of weights (last update below).

## Update (2026-12): TensorRT 11 is strongly typed and needs compute capability ≥ 7.5
Installing the current wheel (`tensorrt-cu12` 11.5) surfaced two breaking changes, checked on the
cluster:
- **No precision flags, no implicit INT8.** `BuilderFlag.FP16` / `BuilderFlag.INT8` and
  `IInt8EntropyCalibrator2` no longer exist; networks are strongly typed, so precision must live in
  the ONNX graph. FP16 now comes from a half-precision export (`export_backbone_head(half=True)`:
  FP16 compute with FP32 at the boundary); INT8 from explicit quantize/dequantize nodes inserted by
  NVIDIA ModelOpt (`quantize_onnx_int8`), still calibrated on *train*-frame BEV pseudo-images.
  The flag + calibrator path is kept for TensorRT ≤ 10 (`build_trt.strongly_typed()` picks).
- **No Volta / Pascal.** Building on a V100 fails with
  `Assertion SmVersion{0x0705} <= smVersion` — TensorRT 11 needs sm_75+ (Turing or newer). The
  P100s and V100s of the cluster's `courses-gpu` partition cannot run it, so the Module 6 benchmark runs on a Turing+ GPU (A100,
  L40S, A6000, H100/H200), and its table records which one. INT8 is also only worth measuring
  there: V100 has no INT8 tensor cores.

## Update: which layers stay in high precision (December 2026)
First INT8 run on an RTX A5000 (epoch-44 LiDAR weights, 300 val frames, Moderate 3D AP R40):
FP16 matched FP32 (49.30 vs 49.24 mAP), but INT8 with every convolution quantized dropped Car
AP from 65.4 to **12.8** while Pedestrian/Cyclist moved far less. Car is scored at 3D IoU 0.7,
the metric most sensitive to box-regression noise, which pointed at the detection head. Four
ModelOpt variants on the same frames:

| INT8 variant | Car | Pedestrian | Cyclist |
|---|---|---|---|
| FP32 (PyTorch) | 65.44 | 34.24 | 48.03 |
| all layers, entropy calibration | 12.77 | 35.23 | 29.27 |
| head output convs in FP16, entropy | 65.98 | 33.33 | 41.13 |
| **head output convs in FP16, max calibration** | **70.24** | **36.76** | **44.23** |
| head + first backbone conv in FP16, entropy | 66.61 | 33.26 | 41.53 |

**Decision:** keep the three 1×1 output convolutions (`/head/conv_{cls,box,dir}`) in FP16 and
calibrate with `max` (`quantize_onnx_int8` defaults). They are ~0.1% of the FLOPs, so the cost
is negligible; everything else runs INT8. 300 frames hold only ~25 cyclists, so differences of
a few points are noise; the benchmark reports the drop on the full val split. Engines are
rebuilt when the weights *or* this recipe change (`weights.sha1` in the engine directory).

## Update: the whole pipeline against the spec's latency budget (December 2026)
TensorRT on the LiDAR network alone barely moved end-to-end latency at first (42.5 → 35.1 ms):
the backbone + head took 4.7 ms of the 42.5, and the rest went to pure-Python rotated NMS and
CPU pillarization with a ~10 MB host-to-GPU copy. Batched rotated NMS on the GPU
(`perceptnet/geometry/rotated_torch.py`, identical keep lists on real frames) and pillarization
on the GPU brought PyTorch to 12.3 ms.

The camera branch was next: YOLO v8m at 1248×384 took ~9–12 ms in PyTorch, and **FP16 made it
slower** (10.1 vs 8.9 ms). At batch 1 the network is launch-bound (~170 small layers dispatched
from Python), not compute-bound. A TensorRT FP16 engine of the backbone + neck up to P3
(`export_camera_neck`, `CameraBranch.use_tensorrt`) takes 3.2 ms, and fusion AP is unchanged
(69.00 / 37.87 / 45.72 vs 68.99 / 37.82 / 45.72 Moderate 3D AP on 300 val frames).

Pipeline per frame on an RTX A5000 (epoch-44 LiDAR weights; the benchmark table in the README
has the final numbers): camera 3.2 ms (budget < 5), LiDAR with INT8 11.0 ms (< 15), fusion +
tracking 3.0 ms (< 5), end-to-end 17.4 ms sequential, 57 FPS (< 25 ms, > 40 FPS). Camera and
LiDAR are independent until fusion, so running them on separate streams or threads would bring
end-to-end close to max(camera, LiDAR) + fusion.

## Update: full val split, final weights (December 2026)
PointPillars after 80 epochs on an RTX A5000; latency over 500 timed runs, AP on all 3,769 val
frames (Moderate 3D AP R40):

| Backend | p50 (ms) | Backbone + head p50 (ms) | Car | mAP |
|---|---|---|---|---|
| PyTorch FP32 | 12.6 | 4.65 | 73.12 | 58.46 |
| TensorRT FP32 | 10.9 | 3.01 | 73.12 | 58.47 |
| **TensorRT FP16** | **9.4** | **1.50** | **73.13** | **58.45** |
| TensorRT INT8 | 9.2 | 1.15 | 72.11 | 57.99 |

**INT8 is not shipped.** It loses 1.004 Car AP, just over rule 4's limit (read as 1 AP point;
read as 1% of Car AP, 0.73 points, it fails by more). `benchmark.deployable_backend` applies the
rule and the pipeline runs the FP16 engine. INT8 would only have saved 0.2 ms a frame anyway:
the network takes 1.5 ms of FP16's 9.4, and the rest is pillarization, decoding and NMS.

The 300-frame check above (epoch 44: INT8 Car 70.2 vs FP32 65.4) made INT8 look free; on the
full split with the final weights it is not. A 300-frame subset cannot resolve a 1-point
difference, so precision decisions use the full split.

Final pipeline per frame (FP16 camera and LiDAR engines, stages run one after another):
camera 3.16 ms, LiDAR 11.12, fusion head 1.54, tracking 1.32; end to end 17.40 ms p50,
18.89 p99, 57.7 FPS. With the PyTorch camera it is 25.9 ms p50, just over the 25 ms budget.
The FP16 camera engine leaves fusion AP unchanged on the full split (mAP 62.42 with either camera).

## Update: INT8 calibration on the retrained model (December 2026)
The retrained LiDAR model (ADR-002: deeper backbone, padded grid; trained with point dropout,
ADR-006) on an RTX A5000, AP on all 3,769 val frames, INT8 head output convolutions in FP16 as
above:

| LiDAR backend | p50 (ms) | Network p50 (ms) | Car | Pedestrian | Cyclist | Car AP drop |
|---|---|---|---|---|---|---|
| PyTorch FP32 | 12.9 | 6.07 | 75.33 | 44.92 | 59.22 | |
| TensorRT FP32 | 10.0 | 3.23 | 75.34 | 44.89 | 59.22 | +0.01 |
| TensorRT FP16 | 8.6 | 1.66 | 75.33 | 44.87 | 58.93 | +0.01 |
| TensorRT INT8, max calibration, 32 frames | 8.3 | 1.23 | 72.98 | 41.78 | 56.07 | −2.35 |
| TensorRT INT8, max calibration, 128 frames | 8.1 | 1.23 | 72.20 | 41.25 | 58.02 | −3.13 |
| TensorRT INT8, entropy calibration, 128 frames | 8.8 | 1.24 | 74.68 | 43.33 | 57.68 | −0.65 |

(The INT8 rows are separate runs on a shared node; their end-to-end times vary by about half a
millisecond between runs, the network times do not.)

**Calibration now uses entropy over 128 frames.** Max calibration sets each range from the
largest activation it sees, so more frames make it worse, not better; the KL-optimal ranges of
entropy calibration clip those outliers. The earlier choice of `max` came from 300 val frames,
which this ADR already found too few to decide on. With entropy, INT8 passes rule 4 (Car −0.65,
also under 1% of Car AP, 0.75) and saves about 0.4 ms of network time, while Pedestrian and
Cyclist lose about 1.5 AP each.

**FP16 still ships.** `benchmark.deployable_backend` used to ship the fastest backend within
the Car limit. In three full benchmark runs of the final model on two nodes of the same
partition, INT8 was faster than FP16 end to end in two (8.1 vs 8.6 ms, 8.8 vs 9.1 ms) and
slower in the third (10.3 vs 10.0 ms, on the same node as the second): the network is 0.4 ms
faster, but pillarization, decoding and NMS run on the host and take most of the time, and the
difference is within run-to-run variation. "Fastest" thus shipped INT8 in two runs and FP16 in
the third. The rule now starts from the most precise backend within the Car limit and steps
down a precision only when that is at least 10% faster end to end, so INT8's accuracy cost
(−0.65 Car, about −1.5 Pedestrian and Cyclist) is paid only for a real speedup. In all three
runs it ships TensorRT FP16.

**Final pipeline** (`results/v1.0.0/benchmark/`, FP16 engines for LiDAR and camera): camera 3.20 ms,
LiDAR 11.11, fusion head 1.58, tracking 1.27; 17.45 ms end to end (57.6 FPS), inside every
budget. Across the three runs (the first with the INT8 LiDAR engine the old rule picked) it
took 14.0–17.5 ms, with the same network times: the host CPU sets the rest. The deployed engines leave fusion AP at 81.24 / 51.02 / 55.92 against 81.26 /
51.25 / 55.91 in PyTorch (Car / Pedestrian / Cyclist, all 3,769 val frames).

## Update: INT8 inside the end-to-end engine, and a rule for every class (December 2026)

With pillarization, decoding and NMS inside one TensorRT engine (ADR-010), the host stops hiding
INT8's saving. The LiDAR stage on an RTX A5000, on all 3,769 val frames, against PyTorch FP32:

| End-to-end engine | p50 | 3D AP change, Car / Ped / Cyc |
|---|---|---|
| FP16 | 2.05 ms | −0.02 / −0.03 / −0.11 |
| INT8 (entropy, head in FP16) | 1.63 ms | −0.65 / −1.59 / −1.53 |

INT8 is 20% faster, so the Car-only rule would ship it. On 2026-12-05 the project tried a
mixed-precision recipe before deciding: more layers in FP16, chosen on dev with the P1 model
(train_core, the recipe adopted in B1). On dev, against FP32:

| INT8 recipe | Car | Ped | Cyc | p50 |
|---|---|---|---|---|
| head in FP16 (as above) | −4.46 | +0.89 | +0.18 | 1.61 ms |
| + block1 and up1 in FP16 | −0.12 | −1.01 | −1.68 | 1.83 ms |
| + all upsampling branches in FP16 | −0.23 | −0.78 | −1.73 | 1.84 ms |

The P1 model is far more sensitive to INT8 on cars than the released one (−4.5 against −0.65).
Keeping the stride-2 path in FP16 fixes cars but costs cyclists 1.7 AP, for a saving of 0.2 ms.

**Decision (2026-12-06):** rule 4 now bounds every class: a lower precision ships only if no
class's Moderate 3D AP drops by a point or more (`benchmark.deployable_backend`). FP16 ships. The
INT8 engines stay available (`trt-e2e-int8`, `--int8-keep-fp16`) for anyone who wants the speed
and accepts the cost.

INT8 calibration runs on the CPU, about 10 minutes for 128 frames: the CUDA provider of
onnxruntime-gpu 1.32 needs CUDA 13, newer than the cluster's driver.
