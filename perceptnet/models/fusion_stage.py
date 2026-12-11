"""PerceptNet's second stage at a fixed size, replayed from a CUDA graph (plan P4).

With the end-to-end LiDAR engine (ADR-010) the proposals arrive in fixed buffers: up to ``D``
detections padded with zeros, and their count, all on the GPU. :class:`FusionStage` runs the
second stage on all ``D`` rows: ROI projection, ROIAlign over the camera map, the fusion head and
the decoding, with the class policy, and with a tracker input the tracker's rows too
(:meth:`PerceptNet.tracker_parts`). Every shape is fixed, so on CUDA each image size gets one
CUDA graph, captured after an eager warm-up and replayed for every frame. A replay is a single
launch instead of about sixty from Python, and nothing waits for the host: the count is read only
when the caller takes the rows (:meth:`PerceptNet.predict`).

Rows past the count are padding. A zero box projects behind the camera, so its image region is
invalid, and its outputs are dropped with the other padding rows. Each row is computed on its own
(ROIAlign per box, the head per row, the decoding per row), so a graph replay equals this stage
run eagerly, bit for bit. Against the unpadded path (:meth:`PerceptNet.image_features`,
:meth:`~PerceptNet.refine` and :meth:`~PerceptNet.decode_refined` on the ``n`` real rows), a row
can differ in its last bits: cuBLAS may choose another algorithm for the head's matrix products
at another row count.
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch

from perceptnet.models.fusion import boxes_lidar_to_image_rois_torch, roi_align_features
from perceptnet.models.perceptnet import TRACKER_KEYS, join_tracker_rows

PROPOSAL_KEYS = ("boxes", "scores", "labels", "class_probs", "features", "n_detections")
OUTPUT_KEYS = ("boxes", "scores", "labels", "cls_logits", "box_refine")


class FusionStage:
    """Callable ``(engine outputs, camera map, calib, image shape) -> padded fused detections``.

    Args:
        net: the :class:`~perceptnet.models.perceptnet.PerceptNet` whose fusion head, class policy
            and camera stride are used (read at every call: a new policy takes effect at once).
        cuda_graph: capture and replay on CUDA (off: run eagerly, the same computation).

    The returned tensors (``boxes``, ``scores``, ``labels``, ``cls_logits``, ``box_refine``, with a
    tracker input also ``TRACKER_KEYS``, each with ``D`` rows, and ``n_detections``) are the graph's
    own buffers: they hold until the next call (:func:`take_detections` copies a frame's rows).
    """

    def __init__(self, net, cuda_graph: bool = True):
        self.net = net
        self.cuda_graph = cuda_graph
        self._graphs: Dict[tuple, tuple] = {}
        self.captures = 0                      # graphs captured so far (one per image size and policy)

    @torch.no_grad()
    def __call__(self, proposals: dict, fmap: torch.Tensor, calib, image_shape) -> dict:
        h, w = int(image_shape[0]), int(image_shape[1])
        m1, p2 = calib.device_matrices(fmap.device)
        inputs = {**{k: proposals[k] for k in PROPOSAL_KEYS}, "fmap": fmap, "m1": m1, "p2": p2}
        if not (self.cuda_graph and fmap.is_cuda):
            return self._compute(inputs, (h, w))
        # a graph replays the kernels it captured, with their parameters' addresses: one per image
        # size, policy and head (the entry keeps the head alive, so its memory is not reused)
        net = self.net
        key = (h, w, tuple(fmap.shape), fmap.dtype, tuple(proposals["boxes"].shape), self._policy_key(),
               id(net.fusion), net.fpn_stride)
        entry = self._graphs.get(key)
        if entry is None:
            entry = (*self._capture(inputs, (h, w)), net.fusion)
            self._graphs[key] = entry
        static_in, static_out, graph, _ = entry
        for k, v in inputs.items():
            static_in[k].copy_(v)              # device to device, ordered on the current stream
        graph.replay()
        return static_out

    def _policy_key(self):
        net = self.net
        policy = getattr(net, "class_policy", None)
        frozen = None if not policy else tuple(sorted(
            (c, s if isinstance(s, str) else tuple(sorted(s.items()))) for c, s in policy.items()))
        tracker = tuple(sorted((getattr(net, "tracker_input", None) or {}).items()))
        return frozen, getattr(net, "score_fusion", "geometric"), tracker

    def _capture(self, inputs: dict, shape: Tuple[int, int]) -> tuple:
        dev = inputs["fmap"].device
        static_in = {k: v.clone() for k, v in inputs.items()}
        side = torch.cuda.Stream(device=dev)
        side.wait_stream(torch.cuda.current_stream(dev))
        with torch.cuda.stream(side):          # warm-up: lazy initialization happens outside the capture
            for _ in range(2):
                self._compute(static_in, shape)
        torch.cuda.current_stream(dev).wait_stream(side)
        graph = torch.cuda.CUDAGraph()
        # thread_local: other threads (the ROS node's) may use CUDA while this one captures
        with torch.cuda.graph(graph, capture_error_mode="thread_local"):
            static_out = self._compute(static_in, shape)
        self.captures += 1
        return static_in, static_out, graph

    def _compute(self, x: dict, shape: Tuple[int, int]) -> dict:
        net = self.net
        boxes = x["boxes"]
        real = torch.arange(boxes.shape[0], device=boxes.device) < x["n_detections"].to(torch.int64)
        rois, valid = boxes_lidar_to_image_rois_torch(boxes, None, shape, matrices=(x["m1"], x["p2"]))
        feats = roi_align_features(x["fmap"], rois, output_size=net.fusion.roi_size,
                                   spatial_scale=1.0 / net.fpn_stride)
        proposals = {"boxes": boxes, "scores": x["scores"], "labels": x["labels"].to(torch.int64),
                     "class_probs": x["class_probs"]}
        fused = net.fusion(x["features"], feats, camera_available=True, image_valid=valid & real)
        out = net.decode_refined(proposals, fused, camera_used=True)
        res = {**out, "cls_logits": fused["cls_logits"], "box_refine": fused["box_refine"],
               "n_detections": x["n_detections"]}
        if getattr(net, "tracker_input", None):         # in the graph: no separate launches per frame
            res.update(net.tracker_parts(proposals, out, fused))
        return res


def take_rows(padded: dict, n: int, keys=OUTPUT_KEYS) -> dict:
    """The first ``n`` rows of each padded tensor, as new tensors (the buffers are reused)."""
    return {k: padded[k][:n].clone() for k in keys}


def take_detections(padded: dict, n: int) -> dict:
    """A frame's detections from the stage's padded outputs (``OUTPUT_KEYS``, first ``n`` rows),
    and with a tracker input the tracker's rows as ``"tracker"`` (:meth:`PerceptNet.tracker_detections`)."""
    out = take_rows(padded, n)
    if TRACKER_KEYS[0] in padded:
        out["tracker"] = join_tracker_rows(out, take_rows(padded, n, TRACKER_KEYS))
    return out


def count(padded: dict) -> int:
    """The number of real rows: reading it is the frame's host synchronization."""
    return int(padded["n_detections"].reshape(-1)[0])


def engine_proposals(raw: dict, n: Optional[int] = None) -> dict:
    """:meth:`PerceptNet.propose`'s dict from the engine's padded outputs (``n`` real rows)."""
    n = count(raw) if n is None else n
    det = take_rows(raw, n, ("boxes", "scores", "class_probs", "features"))
    det["labels"] = raw["labels"][:n].to(torch.int64)
    det["bev_features"] = None                    # not an engine output (only training needs it)
    return det
