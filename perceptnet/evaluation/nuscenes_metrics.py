"""nuScenes detection metrics (Caesar et al., CVPR 2020) on KITTI-style annotation dicts.

nuScenes matches a detection to the nearest unmatched ground-truth box of its class by the
distance between their centers on the ground plane, not by box overlap, at four thresholds
(0.5, 1, 2 and 4 m), and averages AP over them: a box in the right place counts even when its
size or heading is off. The true-positive errors at 2 m then separate what overlap-based AP
folds together:

- ATE: center distance on the ground plane (m)
- ASE: 1 - IoU of the two boxes after aligning their centers and headings (size alone)
- AOE: heading difference (rad)

The computation follows the nuScenes devkit (``nuscenes/eval/detection/algo.py``): precision
is sampled at 101 recall points, AP is its mean above 10% recall after subtracting 10%
precision (and rescaling), and each TP error is the running mean of the matches' errors,
averaged over the recall range reached above 10% (1.0 if none is). Ground truth with no LiDAR
or radar point is not counted (``num_points``, where the annotation has it), and neither
ground truth nor detections beyond a class's range (car 50 m, pedestrian and bicycle 40 m;
measured here from the LiDAR instead of the ego vehicle's origin, about a meter behind it).

Where this differs from the official benchmark: only KITTI's three classes (Cyclist being a
bicycle with a rider), only the front camera's view, and no velocity or attribute errors (AVE,
AAE): the detector predicts neither, so NDS, which weighs both in, is not computed.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

DIST_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)      # m, center distance on the ground plane
TP_DIST = 2.0                                # threshold at which the TP errors are measured
MIN_RECALL = 0.1
MIN_PRECISION = 0.1
N_RECALL = 101
CLASS_RANGE = {"Car": 50.0, "Pedestrian": 40.0, "Cyclist": 40.0}   # nuScenes' car / pedestrian / bicycle
TP_ERRORS = {"ATE": "trans_err", "ASE": "scale_err", "AOE": "orient_err"}


def scale_iou(size_a, size_b) -> float:
    """IoU of two boxes with the same center and heading: their sizes alone."""
    a, b = np.asarray(size_a, dtype=float), np.asarray(size_b, dtype=float)
    inter = float(np.prod(np.minimum(a, b)))
    return inter / (float(np.prod(a)) + float(np.prod(b)) - inter)


def yaw_diff(yaw_a: float, yaw_b: float, period: float = 2 * np.pi) -> float:
    """Smallest absolute heading difference (rad), as nuScenes' ``angle_diff``."""
    diff = (yaw_a - yaw_b + period / 2) % period - period / 2
    if diff > np.pi:
        diff -= 2 * np.pi
    return abs(float(diff))


def _cummean(x: np.ndarray) -> np.ndarray:
    return np.cumsum(x) / np.arange(1, len(x) + 1)


def _in_range(boxes: np.ndarray, cls: str) -> np.ndarray:
    return np.hypot(boxes[:, 0], boxes[:, 1]) <= CLASS_RANGE.get(cls, np.inf)


def accumulate(gt_annos: Sequence[dict], dt_annos: Sequence[dict], cls: str, dist_th: float) -> Optional[dict]:
    """Precision, confidence and TP errors at ``N_RECALL`` recall points for one class at one
    distance threshold; ``None`` if the class has no ground truth to count."""
    gts = []
    for g in gt_annos:
        keep = np.asarray(g["name"]) == cls
        if "num_points" in g:
            keep &= np.asarray(g["num_points"]) > 0
        boxes = np.asarray(g["boxes_lidar"], dtype=float).reshape(-1, 7)[keep]
        gts.append(boxes[_in_range(boxes, cls)])
    npos = sum(len(b) for b in gts)
    if npos == 0:
        return None
    preds = []                                   # (score, frame, box), highest score first
    for i, d in enumerate(dt_annos):
        keep = np.asarray(d["name"]) == cls
        boxes = np.asarray(d["boxes_lidar"], dtype=float).reshape(-1, 7)[keep]
        scores = np.asarray(d["score"], dtype=float)[keep]
        inside = _in_range(boxes, cls)
        preds += [(float(s), i, b) for s, b in zip(scores[inside], boxes[inside])]
    preds.sort(key=lambda p: -p[0])

    taken = [np.zeros(len(b), dtype=bool) for b in gts]
    is_tp, conf = [], []
    errors = {k: [] for k in TP_ERRORS.values()}
    match_conf = []
    for score, i, box in preds:
        j = -1
        if len(gts[i]):
            dist = np.hypot(gts[i][:, 0] - box[0], gts[i][:, 1] - box[1])
            dist[taken[i]] = np.inf
            k = int(np.argmin(dist))
            if dist[k] < dist_th:
                j = k
        is_tp.append(j >= 0)
        conf.append(score)
        if j >= 0:
            taken[i][j] = True
            gt = gts[i][j]
            errors["trans_err"].append(float(np.hypot(gt[0] - box[0], gt[1] - box[1])))
            errors["scale_err"].append(1.0 - scale_iou(gt[3:6], box[3:6]))
            errors["orient_err"].append(yaw_diff(gt[6], box[6]))
            match_conf.append(score)
    if not match_conf:                           # nuScenes' "no predictions" curve
        return {"num_gt": npos, "precision": np.zeros(N_RECALL), "confidence": np.zeros(N_RECALL),
                **{k: np.ones(N_RECALL) for k in errors}}

    tp = np.cumsum(is_tp).astype(float)
    fp = np.cumsum(np.logical_not(is_tp)).astype(float)
    rec_points = np.linspace(0.0, 1.0, N_RECALL)
    recall = tp / npos
    out = {"num_gt": npos,
           "precision": np.interp(rec_points, recall, tp / (tp + fp), right=0),
           "confidence": np.interp(rec_points, recall, np.asarray(conf), right=0)}
    mc = np.asarray(match_conf)[::-1]            # ascending, for np.interp
    for key, vals in errors.items():
        out[key] = np.interp(out["confidence"][::-1], mc, _cummean(np.asarray(vals))[::-1])[::-1]
    return out


def calc_ap(md: dict) -> float:
    """AP (fraction) from :func:`accumulate`'s curve, as the nuScenes devkit computes it."""
    prec = md["precision"][round(100 * MIN_RECALL) + 1:] - MIN_PRECISION
    prec[prec < 0] = 0.0
    return float(np.mean(prec)) / (1.0 - MIN_PRECISION)


def calc_tp(md: dict, key: str) -> float:
    """Mean TP error over the recall reached above ``MIN_RECALL`` (1.0 if none is)."""
    first = round(100 * MIN_RECALL) + 1
    nonzero = np.nonzero(md["confidence"])[0]
    last = int(nonzero[-1]) if len(nonzero) else 0
    if last < first:
        return 1.0
    return float(np.mean(md[key][first: last + 1]))


def nuscenes_eval(gt_annos: Sequence[dict], dt_annos: Sequence[dict], classes: Sequence[str]) -> Dict:
    """Per class: AP (%) at each distance threshold and their mean, ATE (m), ASE, AOE (rad) and
    the number of ground-truth boxes counted; ``summary``: their means over the classes that
    have ground truth."""
    per_class = {}
    for cls in classes:
        curves = {th: accumulate(gt_annos, dt_annos, cls, th) for th in DIST_THRESHOLDS}
        if curves[TP_DIST] is None:
            continue
        aps = {f"{th:g}": 100.0 * calc_ap(md) for th, md in curves.items()}
        per_class[cls] = {"AP": aps, "mAP": float(np.mean(list(aps.values()))),
                          **{name: calc_tp(curves[TP_DIST], key) for name, key in TP_ERRORS.items()},
                          "num_gt": curves[TP_DIST]["num_gt"]}
    summary = {"mAP": float(np.mean([v["mAP"] for v in per_class.values()])) if per_class else 0.0}
    for name in TP_ERRORS:
        summary[f"m{name}"] = float(np.mean([v[name] for v in per_class.values()])) if per_class else 1.0
    return {"classes": per_class, "summary": summary,
            "protocol": "nuScenes detection metrics (center-distance AP at 0.5/1/2/4 m, TP errors at 2 m), "
                        "KITTI classes, front camera view, no velocity / attributes"}
