"""Score the native nuScenes model (ADR-013): predict every keyframe, then nuScenes' metrics.

``evaluate_native`` runs a ``sample -> {boxes, scores, labels, velocity}`` function over a
:class:`perceptnet.data.nuscenes_native.NuScenesNativeDataset`, turns the detections into the
annotation dicts :func:`perceptnet.evaluation.nuscenes_metrics.nuscenes_eval` reads (with each
detection's attribute from :func:`~perceptnet.evaluation.nuscenes_metrics.default_attribute`), and
scores all keyframes, then the night keyframes and the rain keyframes (scene descriptions that
mention them), the per-condition result ADR-013 asks for.
"""

from __future__ import annotations

import math
import time
from typing import Callable, Dict, Optional, Sequence, Tuple

import numpy as np
import torch

from perceptnet.data.nuscenes_dataset import quaternion_to_matrix
from perceptnet.evaluation.nuscenes_metrics import default_attribute, nuscenes_eval
from perceptnet.evaluation.runner import _as_is, _FramesWithAnnotations

CONDITIONS = ("night", "rain")


def detections_to_native_anno(out: dict, classes: Sequence[str]) -> dict:
    """A detection dict (tensors or arrays) as a nuScenes-metric annotation."""
    def arr(x):
        return x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)

    boxes = arr(out["boxes"]).reshape(-1, 7).astype(np.float64)
    labels = arr(out["labels"]).reshape(-1).astype(int)
    vel = arr(out["velocity"]).reshape(-1, 2).astype(np.float64) if "velocity" in out else np.zeros((len(boxes), 2))
    names = np.array([classes[i] for i in labels], dtype=object)
    return {"name": names, "boxes_lidar": boxes, "score": arr(out["scores"]).reshape(-1).astype(np.float64),
            "velocity": vel, "attribute": np.array([default_attribute(n, v) for n, v in zip(names, vel)], dtype=object)}


def condition_mask(gt_annos: Sequence[dict], word: str) -> np.ndarray:
    return np.array([word in str(g.get("description", "")).lower() for g in gt_annos], dtype=bool)


def evaluate_native(predict_fn: Callable[[dict], dict], dataset, classes: Sequence[str],
                    indices: Optional[Sequence[int]] = None, num_workers: int = 0, log_every: int = 0,
                    annos_out: Optional[dict] = None) -> Tuple[Dict, Dict]:
    """``(results, timing)``: ``results`` is :func:`nuscenes_eval`'s over every keyframe, plus
    ``conditions`` (night, rain: the same metrics on those keyframes, with their counts)."""
    indices = list(range(len(dataset))) if indices is None else list(indices)
    frames = _FramesWithAnnotations(dataset, indices)
    if num_workers > 0:
        it = torch.utils.data.DataLoader(frames, batch_size=None, shuffle=False, num_workers=num_workers,
                                         collate_fn=_as_is, prefetch_factor=2)
    else:
        it = (frames[k] for k in range(len(frames)))
    gt_annos, dt_annos, times = [], [], []
    for n, (sample, gt) in enumerate(it):
        t0 = time.perf_counter()
        out = predict_fn(sample)
        times.append(time.perf_counter() - t0)
        dt_annos.append(detections_to_native_anno(out, classes))
        gt_annos.append(gt)
        if log_every and (n + 1) % log_every == 0:
            print(f"  {n + 1}/{len(indices)} keyframes, {1000 * np.mean(times):.0f} ms each", flush=True)
    if annos_out is not None:
        annos_out.update({"gt": gt_annos, "dt": dt_annos})
    results = nuscenes_eval(gt_annos, dt_annos, classes)
    results["conditions"] = {}
    for word in CONDITIONS:
        mask = condition_mask(gt_annos, word)
        if mask.any():
            sub = nuscenes_eval([g for g, m in zip(gt_annos, mask) if m], [d for d, m in zip(dt_annos, mask) if m],
                                classes)
            results["conditions"][word] = {"keyframes": int(mask.sum()), **sub["summary"],
                                           "AP": {c: v["mAP"] for c, v in sub["classes"].items()}}
    timing = {"mean_ms": 1000 * float(np.mean(times)) if times else 0.0, "frames": len(times)}
    return results, timing


def yaw_quaternion(yaw: float):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def to_submission(token: str, det: dict, ego: dict) -> list:
    """One keyframe's detections (vehicle frame, as :func:`detections_to_native_anno` gives them) in
    the devkit's global-frame submission format; ``ego`` is the lidar sample's ego pose record."""
    R = quaternion_to_matrix(ego["rotation"])
    t = np.asarray(ego["translation"], dtype=float)
    out = []
    for b, n, s, v, a in zip(det["boxes_lidar"], det["name"], det["score"], det["velocity"], det["attribute"]):
        center = R @ b[:3] + t
        vg = R[:2, :2] @ np.asarray(v, dtype=float)
        out.append({"sample_token": token, "translation": center.tolist(), "size": [float(b[4]), float(b[3]),
                    float(b[5])], "rotation": quat_mul(list(ego["rotation"]), yaw_quaternion(float(b[6]))),
                    "velocity": vg.tolist(), "detection_name": str(n), "detection_score": float(s),
                    "attribute_name": str(a)})
    return out


def submission_meta() -> dict:
    """The submission's ``meta``: a LiDAR-only model."""
    return {"use_camera": False, "use_lidar": True, "use_radar": False, "use_map": False, "use_external": False}


def format_native_results(results: dict) -> str:
    """A short table: NDS, mAP and the TP errors, then AP per class and per condition."""
    s = results["summary"]
    head = f"NDS {s.get('NDS', float('nan')):.2f}  mAP {s['mAP']:.2f}  " + "  ".join(
        f"{k} {v:.3f}" for k, v in s.items() if k not in ("mAP", "NDS"))
    rows = [head, "| class | AP | ATE | ASE | AOE | AVE | AAE |", "|---|---|---|---|---|---|---|"]
    for c, v in results["classes"].items():
        rows.append(f"| {c} | {v['mAP']:.2f} | " + " | ".join(
            f"{v.get(k, float('nan')):.3f}" for k in ("ATE", "ASE", "AOE", "AVE", "AAE")) + " |")
    for word, v in results.get("conditions", {}).items():
        rows.append(f"{word}: {v['keyframes']} keyframes, mAP {v['mAP']:.2f}, NDS {v.get('NDS', float('nan')):.2f}")
    return "\n".join(rows)
