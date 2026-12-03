# ADR-004: TensorRT INT8 strategy + ONNX subgraph boundaries

**Status:** Accepted

## Context
Naive PyTorch inference is too slow for the 10 Hz real-time target. NVIDIA TensorRT gives 3–5× speedups via FP16/INT8, but only ingests a static, supported op set — and some of our pipeline (dynamic point counts, scatter ops) doesn't export cleanly.

## Decision
1. **Keep pillarization/scatter OUTSIDE the ONNX graph.** Export only the dense **BEV pseudo-image → detection-head** subgraph (`perceptnet.optimization.export_onnx.BackboneHead`). Point→pillar grouping stays as Python/CUDA pre-processing. The camera branch exports via Ultralytics' own `yolo export`.
2. **Export camera and LiDAR backbones separately** rather than one mega-graph (the dynamic ROI count between them defeats single-graph export).
3. **Verify every exported subgraph against ONNX Runtime on CPU** before handing it to TensorRT (`verify_onnx`), so op-support breaks surface on the laptop, not the GPU box.
4. **Precision ladder:** FP32 baseline → FP16 (expected ~2× speedup, <1% mAP drop) → INT8 with calibration on a representative set of real BEV pseudo-images. Adopt INT8 only if the Car-Moderate mAP drop stays **< 1%**; otherwise ship FP16.

## Consequences
- **+** Robust, debuggable export; the brittle scatter ops never reach TensorRT.
- **+** CPU ORT parity check is runnable in CI without a GPU.
- **−** Pre/post-processing (pillarization, NMS, decode) is not TensorRT-accelerated — acceptable since the dense backbone dominates latency.
- **−** INT8 calibration data must be curated and stored; the accuracy/speed trade-off is measured per-release (numbers are TARGETS until the GPU run).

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
  course GPUs (P100, V100) cannot run it, so the Module 6 benchmark runs on a Turing+ GPU (A100,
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
