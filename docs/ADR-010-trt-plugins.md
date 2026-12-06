# ADR-010: Pre- and post-processing as TensorRT plugins

**Status:** Accepted (December 2026). The feasibility spike passed. The pre- and
post-processing plugins work and reproduce the reference exactly; the end-to-end engine is in
progress.

## Context

With TensorRT FP16 the LiDAR network takes about 1.7 ms of the LiDAR stage's 11 ms on an RTX
A5000 (ADR-004). The rest runs as eager PyTorch around the engine: pillarization, the pillar
feature net and scatter, box decoding, and rotated NMS. That is many small GPU steps and about
17 host-device synchronizations per scan, and NMS's greedy sweep runs on the CPU. After the
host-side fixes in the ROS node (ADR-007), the model is 14 of the node's 20 ms per scan, and
these steps are most of it.

On 2026-12-05 the project chose to move this work into the TensorRT engine as plugins rather
than tune it in PyTorch. The PyTorch code stays as the reference implementation, and it remains
what runs on CPUs and in the tests.

## Decision

**Our own plugin library.**
- **Interface:** the plugins implement the IPluginV3 interfaces (`IPluginV3OneCore`, `IPluginV3OneBuild`,
  `IPluginV3OneRuntime`, creators from `IPluginCreatorV3One`), compiled into
  `libperceptnet_trt_plugins.so` (`csrc/trt_plugins/`, `make plugins`).
- **Loading:** TensorRT loads the library through its plugin registry (`IPluginRegistry::loadLibrary`;
  from Python `perceptnet.optimization.plugins.load_plugins()`). The library exports the two
  functions TensorRT's own plugin libraries export, `getCreators` and `setLoggerFinder`.
- **Headers and dependencies:** the library uses TensorRT's C++ headers only. The pip wheels ship
  none, so `csrc/trt_plugins/build.sh` fetches them from NVIDIA's open-source TensorRT repository
  at the tag of the installed TensorRT. The library is not linked against libnvinfer, and it links
  the CUDA runtime statically, so it depends on nothing but the C/C++ runtime.
- **GPUs:** it carries code for every GPU generation TensorRT 11 supports (sm_75 to sm_90), plus PTX.

**Fixed-size outputs.** Each plugin writes buffers of its maximum size: up to 12,000 pillars and
100 detections, with a count. TensorRT supports data-dependent output shapes (size tensors and an
output allocator at runtime), but fixed shapes keep the engine capturable in a CUDA graph and
the outputs easy to compare.

**The reference stays the specification.** Each plugin must reproduce the PyTorch reference:
- the same pillar sets on every val frame;
- the same detection candidates;
- the same NMS keep lists on at least 99.9% of frames, where differences may only come from IoUs
  within 1e-6 of the threshold.

Where the reference itself is not deterministic, it is made deterministic first:
- ties at the 12,000-pillar cut;
- unstable sorts in NMS;
- CPU versus GPU division in pillar indices, heading wrapping and the feature gather.

**NVIDIA's open-source PointPillars plugins** serve as reference only. They use the deprecated
IPluginV2 interface, pick pillars in arrival order (so their pillar sets differ from ours), and
have no rotated NMS.

## Feasibility spike

The spike (`scripts/trt_plugin_spike.py`, `cluster/explorer/plugin_spike.sbatch`) used one trivial
plugin, `perceptnet::Scale` (y = scale · x). It was built with CUDA 12.3 against the TensorRT 11.5
headers and run on an RTX A5000 with TensorRT 11.5.0.63, in the cluster venv and in the ROS 2
image (`docker/perceptnet_ros2_cuda.def`):

| Check | FP32 | FP16 |
|---|---|---|
| Engine built around the plugin, serialized, run | exact | max error 0.0039 (within half an FP16 ulp) |
| `execute_async_v3` captured in a CUDA graph, replayed on new data | exact | same |
| One graph replay, 1M elements | 0.014 ms | 0.006 ms |

Both environments gave identical results. Go.

## Pre-processing plugins (P3.2)

**`perceptnet::Pillarize`** (`csrc/trt_plugins/pillarize.cu`) builds pillars entirely on the
GPU with fixed-size work:
1. a cell key per point;
2. a stable CUB radix sort;
3. run-length encoding;
4. for the cap, a second sort of the runs by (points short of the maximum, cell), the first
   12,000 flagged and compacted back into cell order.

It outputs where each pillar's points start in the sorted order, how many it keeps, and its
cell.

**`perceptnet::PillarFeatureScatter`** (`pfn_scatter.cu`) runs one CUDA block per pillar and
one thread per channel:
- per point, relu(W′f + b′) with BatchNorm folded into the linear layer, maxed over the pillar's
  real points;
- the constant relu(b′) of the padded rows the reference would add, applied once;
- the result written into the BEV canvas.

The folded weights enter as constant tensors of the network, so TensorRT stores them and the
plugin allocates nothing.

Both are tested against `perceptnet/optimization/plugin_reference.py`, the executable
specification. That specification is itself tested against the reference model
(`tests/test_plugin_reference.py`). The tests use `scripts/plugin_parity.py` on an RTX A5000:

| Check | Result |
|---|---|
| Pillar sets, synthetic clouds (cap binding with ties, empty, all out of range) | identical |
| Pillar sets, 40 KITTI tracking scans at the spec's settings | identical |
| Pillar sets, all 3,769 KITTI val frames (an equality check) | identical |
| Canvas vs specification / vs the model's `pseudo_image`, the released weights, 40 scans | ≤ 8.3e-5 / ≤ 8.3e-5 |
| Pillarize, one call (CUDA graph) | 0.139 ms |
| Pillarize + PillarFeatureScatter, one scan (CUDA graph) | 0.267 ms |

The PyTorch path spends about 3.5 ms of GPU time on the same steps. Most of the remaining 0.13 ms
is clearing the 56 MB FP32 canvas.

**A difference the reference had between devices.** For `tensor / python_float`, PyTorch on
CUDA multiplies by the float32 reciprocal, while on the CPU it really divides. Pillar indices
were computed that way, so a point lying on a cell boundary could fall into neighbouring pillars
on CPU and GPU: 92 of 122,320 points of one KITTI scan did. The reference now writes the
reciprocal multiply out (`lidar_branch.float32_reciprocal`), which is what every GPU result used,
so trained models and published numbers are unchanged. The plugin computes it the same way. Heading
wrapping (`limit_period`) and the BEV feature gather divided the same way and now do the same.

## Post-processing plugins (P3.3)

**`perceptnet::AnchorTopK`** (`csrc/trt_plugins/postprocess.cu`) turns the head's maps into the
first stage's candidates:
1. a 32-bit key per anchor: the inverted bits of its best class probability, or an invalid key
   below the score threshold (probabilities are non-negative, so their bits order like their
   values);
2. one stable CUB radix sort of (key, anchor) over all 321,408 anchors, so equal scores keep
   anchor order;
3. the first 1,000 decoded with the direction classifier, with their class probabilities.

**`perceptnet::RotatedNMSGather`** takes the candidates to what the fusion head needs:
1. each candidate's corners and bounds;
2. a 64-bit suppression mask, one warp per word: a lane clips at most two pairs whose bounds
   overlap, with `rotated_torch`'s Sutherland–Hodgman clipping, and two ballots assemble the word;
3. the greedy sweep, 64 candidates at a time. One thread decides a block from its diagonal words,
   the warp folds the kept rows into the rest of the removed set, and three more warps load the
   next block meanwhile. It stops at 100 kept;
4. each kept candidate's box, score, label and class probabilities, and the BEV feature vector
   under its center.

**Matching PyTorch bit for bit.** The arithmetic that decides selections uses explicitly rounded
operations (`__fmul_rn` and friends, which the compiler never fuses into FMAs) in the order
PyTorch's kernels round. Two details of PyTorch had to be copied:
- it sums the polygon area's 8 vertex slots as a warp-shuffle tree, ((0+1)+(2+3))+((4+5)+(6+7)),
  not left to right;
- its min and max propagate NaN, so a box with a NaN corner overlaps nothing (`fminf` would skip
  the NaN).

Both plugins are tested with `scripts/plugin_parity.py postprocess`, against the specification
and against the model's own decode, on an RTX A5000:

| Check | Result |
|---|---|
| Synthetic head maps: ties at the 1,000-candidate cut, 200 and 0 candidates, boxes equal to their anchors, NaN and ±inf | identical |
| 40 KITTI tracking scans and all 3,769 KITTI val frames, released PointPillars weights | candidates, keep lists, kept rows and features identical; equal to the model's decode |
| AnchorTopK + RotatedNMSGather, one scan (CUDA graph) | 0.12–0.14 ms on KITTI scans, 0.17 ms with 1,000 candidates |
| The PyTorch path they replace (decode, NMS, gather) | 4.7 ms per scan (host clock, with its syncs) |

The keep lists matched on every frame; the acceptance rule had allowed 0.1% of frames to differ
at IoUs within 1e-6 of the threshold.

**Where the time goes.** On a KITTI scan with 308 candidates (0.119 ms in total):
- the radix sort over all anchors takes half, 61 µs with its histogram and memsets;
- the mask takes 18 µs, the sweep 14 µs and scoring 12 µs;
- decoding, gathering and corners take 15 µs together.

The sort costs the same on every scan; a top-k selection that sorts only the candidates could
halve the total later. The first version clipped all of a row's overlapping pairs in one thread
and took 0.34 ms: candidates crowd around objects, so a few threads clipped dozens of pairs each.

**Limits.**
- RotatedNMSGather implements the spec's class-agnostic rotated NMS.
- It handles up to 2,048 candidates: the sweep's warp holds one 64-bit word per lane.
- Score thresholds must be positive.

## Consequences

- **Build:** building the plugins needs nvcc (on the cluster `module load cuda/12.3.0`, matching the
  nodes' 545 driver).
- **Loading:** engines that contain plugins need the library loaded before they are deserialized.
- **Engine cache:** the library's SHA-256 joins the engine fingerprint, so changed plugin code
  rebuilds the engines.
- **TensorRT upgrades:** a new TensorRT version means fetching its headers and rebuilding the
  library. The plugin interfaces are versioned, which keeps the cost of an upgrade small.
- **CPU-only use:** CPUs and the test suite keep running the PyTorch reference; nothing about
  CPU-only use changes.
- **Next steps:**
  1. Make the reference deterministic (P3.1). Done: ties at the candidate cut, in NMS and at the
     pillar cap, and the divisions above. The parity runs compare with the reference directly on
     every frame, so no cached digests are needed.
  2. Decoding with top-k, and rotated NMS with feature gathering (P3.3). Done.
  3. One end-to-end engine from points to boxes (P3.4).
