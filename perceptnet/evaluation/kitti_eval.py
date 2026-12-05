"""KITTI-style 3D / BEV detection mAP.

Implements the standard detection-AP machinery (sort detections by score, greedily
match each to an unmatched ground-truth box above an IoU threshold, integrate the
precision-recall curve). Pure NumPy; the IoU primitive is shared with the tracker
and fusion modules (:mod:`perceptnet.geometry.iou`).

KITTI's official thresholds: Car @ IoU 0.7, Pedestrian/Cyclist @ IoU 0.5. The
easy/moderate/hard split is a filter on ground-truth box height / occlusion /
truncation; :func:`kitti_difficulty_mask` builds that filter when the metadata is
available.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import numpy as np

from perceptnet.geometry.iou import iou_2d, iou_3d, iou_bev

# Default KITTI IoU thresholds by class name.
DEFAULT_IOU_THRESHOLDS = {"Car": 0.7, "Pedestrian": 0.5, "Cyclist": 0.5}

# KITTI difficulty definitions (min 2D box height in px, max occlusion, max truncation).
KITTI_DIFFICULTY = {
    "easy": dict(min_height=40, max_occlusion=0, max_truncation=0.15),
    "moderate": dict(min_height=25, max_occlusion=1, max_truncation=0.30),
    "hard": dict(min_height=25, max_occlusion=2, max_truncation=0.50),
}


def average_precision(precision: np.ndarray, recall: np.ndarray, method: str = "area") -> float:
    """Average precision from a precision-recall curve.

    Args:
        precision, recall: equal-length arrays, ordered by decreasing score.
        method: ``"area"`` (all-point interpolation, VOC2010+/COCO) or ``"11point"``
            (VOC2007).
    """
    precision = np.asarray(precision, dtype=np.float64)
    recall = np.asarray(recall, dtype=np.float64)
    if precision.size == 0:
        return 0.0

    if method == "11point":
        ap = 0.0
        for t in np.linspace(0, 1, 11):
            mask = recall >= t
            ap += (precision[mask].max() if np.any(mask) else 0.0) / 11.0
        return float(ap)

    # All-point interpolation: area under the monotonic upper envelope of the curve.
    mrec = np.concatenate([[0.0], recall, [1.0]])
    mpre = np.concatenate([[0.0], precision, [0.0]])
    for i in range(len(mpre) - 1, 0, -1):
        mpre[i - 1] = max(mpre[i - 1], mpre[i])
    idx = np.where(mrec[1:] != mrec[:-1])[0]
    return float(np.sum((mrec[idx + 1] - mrec[idx]) * mpre[idx + 1]))


def _ap_for_class(
    pred_boxes: List[np.ndarray],
    pred_scores: List[np.ndarray],
    gt_boxes: List[np.ndarray],
    iou_fn,
    iou_threshold: float,
    ap_method: str = "area",
) -> Dict[str, float]:
    """AP for a single class across frames.

    Each ``*_per_frame`` list is indexed by frame; entry shapes are ``(Ni, 7)`` /
    ``(Ni,)`` / ``(Mi, 7)``.
    """
    # Flatten detections, remembering their frame.
    flat = []  # (score, frame_idx, det_idx_in_frame)
    for f, scores in enumerate(pred_scores):
        for j, s in enumerate(np.asarray(scores).reshape(-1)):
            flat.append((float(s), f, j))
    flat.sort(key=lambda r: r[0], reverse=True)

    total_gt = int(sum(len(np.asarray(g).reshape(-1, 7)) for g in gt_boxes))
    if total_gt == 0:
        return {"ap": 0.0, "num_gt": 0, "num_pred": len(flat)}

    matched = {f: np.zeros(len(np.asarray(gt_boxes[f]).reshape(-1, 7)), dtype=bool) for f in range(len(gt_boxes))}
    tp = np.zeros(len(flat))
    fp = np.zeros(len(flat))

    for rank, (_, f, j) in enumerate(flat):
        gts = np.asarray(gt_boxes[f]).reshape(-1, 7)
        if len(gts) == 0:
            fp[rank] = 1
            continue
        det = np.asarray(pred_boxes[f]).reshape(-1, 7)[j][None, :]
        ious = iou_fn(det, gts)[0]
        best = int(np.argmax(ious))
        if ious[best] >= iou_threshold and not matched[f][best]:
            tp[rank] = 1
            matched[f][best] = True
        else:
            fp[rank] = 1

    tp_cum = np.cumsum(tp)
    fp_cum = np.cumsum(fp)
    recall = tp_cum / total_gt
    precision = tp_cum / np.maximum(tp_cum + fp_cum, 1e-9)
    ap = average_precision(precision, recall, method=ap_method)
    return {"ap": ap, "num_gt": total_gt, "num_pred": len(flat)}


def eval_kitti_3d(
    predictions: Sequence[dict],
    ground_truths: Sequence[dict],
    classes: Sequence[str],
    iou_thresholds: Optional[Dict[str, float]] = None,
    metric: str = "3d",
    ap_method: str = "area",
) -> Dict[str, float]:
    """Per-class detection AP over a dataset.

    Args:
        predictions: per-frame dicts with keys ``boxes`` ``(N,7)``, ``scores`` ``(N,)``,
            ``labels`` ``(N,)`` (label values must be in ``classes``).
        ground_truths: per-frame dicts with keys ``boxes`` ``(M,7)``, ``labels`` ``(M,)``.
        classes: class names to evaluate, e.g. ``["Car", "Pedestrian", "Cyclist"]``.
        iou_thresholds: per-class IoU threshold (defaults to KITTI's).
        metric: ``"3d"`` or ``"bev"``.

    Returns:
        ``{class_name: AP}`` plus ``"mAP"`` (mean over classes).
    """
    if len(predictions) != len(ground_truths):
        raise ValueError("predictions and ground_truths must have the same number of frames")
    iou_thresholds = iou_thresholds or DEFAULT_IOU_THRESHOLDS
    iou_fn = iou_3d if metric == "3d" else iou_bev

    results: Dict[str, float] = {}
    for cls in classes:
        thr = iou_thresholds.get(cls, 0.5)
        pred_boxes, pred_scores, gt_boxes = [], [], []
        for pred, gt in zip(predictions, ground_truths):
            pm = np.asarray(pred.get("labels", [])).reshape(-1) == cls
            gm = np.asarray(gt.get("labels", [])).reshape(-1) == cls
            pb = np.asarray(pred.get("boxes", np.zeros((0, 7)))).reshape(-1, 7)
            ps = np.asarray(pred.get("scores", np.zeros(0))).reshape(-1)
            gb = np.asarray(gt.get("boxes", np.zeros((0, 7)))).reshape(-1, 7)
            pred_boxes.append(pb[pm])
            pred_scores.append(ps[pm])
            gt_boxes.append(gb[gm])
        results[cls] = _ap_for_class(pred_boxes, pred_scores, gt_boxes, iou_fn, thr, ap_method)["ap"]

    results["mAP"] = float(np.mean([results[c] for c in classes])) if classes else 0.0
    return results


def kitti_difficulty_mask(
    heights: np.ndarray, occlusions: np.ndarray, truncations: np.ndarray, difficulty: str
) -> np.ndarray:
    """Boolean mask selecting ground-truth objects of a given KITTI difficulty."""
    cfg = KITTI_DIFFICULTY[difficulty]
    heights = np.asarray(heights)
    occlusions = np.asarray(occlusions)
    truncations = np.asarray(truncations)
    return (
        (heights >= cfg["min_height"])
        & (occlusions <= cfg["max_occlusion"])
        & (truncations <= cfg["max_truncation"])
    )


# =========================================================================== #
# Official KITTI protocol
# =========================================================================== #
# A port of the KITTI devkit's evaluation logic (as reimplemented in Python by
# second.pytorch / OpenPCDet ``kitti_object_eval_python/eval.py``), without numba.
# Differences from the simplified ``eval_kitti_3d`` above, all of which change the
# reported numbers:
#   * difficulty: GT boxes failing the Easy/Moderate/Hard height / occlusion /
#     truncation limits are *ignored* (a detection on them is neither TP nor FP);
#   * neighbor classes: Van counts as ignored for Car, Person_sitting for Pedestrian;
#   * detections whose projected 2D box is shorter than the difficulty's minimum
#     height are ignored rather than counted as false positives;
#   * precision is sampled at 41 score thresholds chosen from the TP scores, then
#     averaged over 11 (R11, pre-2019 leaderboard) or 40 (R40, current) recall points.
# DontCare regions only matter for the 2D-box metric (``"2d"``): an unmatched
# detection lying mostly inside one (intersection / detection area above the class
# threshold) is not counted as a false positive.

DIFFICULTIES = ("easy", "moderate", "hard")
_MIN_HEIGHT = (40, 25, 25)
_MAX_OCCLUSION = (0, 1, 2)
_MAX_TRUNCATION = (0.15, 0.30, 0.50)
_NEIGHBOR_CLASS = {"car": "van", "pedestrian": "person_sitting"}
_NO_DETECTION = -1e7
N_SAMPLE_PTS = 41


def _clean_data(gt_anno: dict, dt_anno: dict, cls: str, difficulty: int):
    """Per-box ignore flags for one class / difficulty (KITTI ``clean_data``).

    ``ignored_gt``: 0 = counts, 1 = ignored (neighbor class or too hard), -1 = other
    class. ``ignored_dt``: 0 = counts, 1 = ignored (too small in the image), -1 = other
    class.
    """
    cls = cls.lower()
    gt_names = [str(n).lower() for n in gt_anno["name"]]
    gt_h = gt_anno["bbox"][:, 3] - gt_anno["bbox"][:, 1] if len(gt_names) else np.zeros(0)
    ignored_gt = np.full(len(gt_names), -1, dtype=np.int64)
    num_valid = 0
    for i, name in enumerate(gt_names):
        if name == cls:
            valid_class = 1
        elif _NEIGHBOR_CLASS.get(cls) == name:
            valid_class = 0
        else:
            valid_class = -1
        too_hard = (
            gt_anno["occluded"][i] > _MAX_OCCLUSION[difficulty]
            or gt_anno["truncated"][i] > _MAX_TRUNCATION[difficulty]
            or gt_h[i] <= _MIN_HEIGHT[difficulty]
        )
        if valid_class == 1 and not too_hard:
            ignored_gt[i] = 0
            num_valid += 1
        elif valid_class == 0 or (valid_class == 1 and too_hard):
            ignored_gt[i] = 1

    dt_names = [str(n).lower() for n in dt_anno["name"]]
    ignored_dt = np.full(len(dt_names), -1, dtype=np.int64)
    if len(dt_names):
        dt_h = np.abs(dt_anno["bbox"][:, 3] - dt_anno["bbox"][:, 1])
        for j, name in enumerate(dt_names):
            if dt_h[j] < _MIN_HEIGHT[difficulty]:
                ignored_dt[j] = 1
            elif name == cls:
                ignored_dt[j] = 0
    return num_valid, ignored_gt, ignored_dt


def _compute_statistics(overlaps, dt_scores, ignored_gt, ignored_dt, candidates, dc_overlaps=None,
                        min_overlap: float = 0.0, thresh: float = 0.0, compute_fp: bool = False):
    """Greedy GT-centric matching for one frame (KITTI ``compute_statistics_jit``).

    ``candidates[i]`` lists, in index order, the detections overlapping GT ``i`` by
    more than the class's minimum overlap. Returns ``(tp, fp, fn, tp_scores)``.
    """
    det_size = len(dt_scores)
    assigned = np.zeros(det_size, dtype=bool)
    below = (dt_scores < thresh) if compute_fp else np.zeros(det_size, dtype=bool)
    tp = fn = 0
    tp_scores = []
    for i in range(len(ignored_gt)):
        if ignored_gt[i] == -1:
            continue
        det_idx, valid, max_overlap, assigned_ignored = -1, _NO_DETECTION, 0.0, False
        for j in candidates[i]:
            if ignored_dt[j] == -1 or assigned[j] or below[j]:
                continue
            if not compute_fp:
                if dt_scores[j] > valid:
                    det_idx, valid = j, dt_scores[j]
            elif (overlaps[j, i] > max_overlap or assigned_ignored) and ignored_dt[j] == 0:
                max_overlap, det_idx, valid, assigned_ignored = overlaps[j, i], j, 1.0, False
            elif valid == _NO_DETECTION and ignored_dt[j] == 1:
                det_idx, valid, assigned_ignored = j, 1.0, True
        if valid == _NO_DETECTION:
            if ignored_gt[i] == 0:
                fn += 1
        elif ignored_gt[i] == 1 or ignored_dt[det_idx] == 1:
            assigned[det_idx] = True
        else:
            tp += 1
            tp_scores.append(dt_scores[det_idx])
            assigned[det_idx] = True
    fp = 0
    if compute_fp:
        unmatched = ~(assigned | (ignored_dt == -1) | (ignored_dt == 1) | below)
        if dc_overlaps is not None and dc_overlaps.size:
            # 2D metric only: detections mostly inside a DontCare region are not FPs
            unmatched &= ~(dc_overlaps > min_overlap).any(axis=1)
        fp = int(np.sum(unmatched))
    return tp, fp, fn, tp_scores


def _get_thresholds(scores: np.ndarray, num_gt: int, num_sample_pts: int = N_SAMPLE_PTS):
    """Score thresholds at (roughly) evenly spaced recall positions (KITTI devkit)."""
    scores = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    current_recall = 0.0
    thresholds = []
    for i, score in enumerate(scores):
        l_recall = (i + 1) / num_gt
        r_recall = (i + 2) / num_gt if i < len(scores) - 1 else l_recall
        if (r_recall - current_recall) < (current_recall - l_recall) and i < len(scores) - 1:
            continue
        thresholds.append(score)
        current_recall += 1.0 / (num_sample_pts - 1.0)
    return thresholds


def _exact_precision_recall(frames, total_gt: int, tp_scores):
    """PR points at every TP score (sweeping the score threshold down)."""
    precisions, recalls = [], []
    for t in sorted(set(tp_scores), reverse=True):
        tp = fp = 0
        for fr in frames:
            a, b, _, _ = _compute_statistics(*fr[:6], min_overlap=fr[6], thresh=t, compute_fp=True)
            tp, fp = tp + a, fp + b
        precisions.append(tp / max(tp + fp, 1))
        recalls.append(tp / total_gt)
    return np.array(precisions), np.array(recalls)


def _interpolated_ap(precisions: np.ndarray, recalls: np.ndarray, positions: np.ndarray) -> float:
    """Mean over recall positions of the max precision at recall >= position."""
    vals = [precisions[recalls >= r - 1e-9].max() if np.any(recalls >= r - 1e-9) else 0.0 for r in positions]
    return float(np.mean(vals) * 100)


def _dontcare_overlaps(dt_anno: dict, gt_anno: dict) -> np.ndarray:
    """``(N_dt, N_dontcare)`` intersection over *detection* area (KITTI criterion 0)."""
    dc = np.asarray(gt_anno["bbox"], dtype=np.float64).reshape(-1, 4)[np.asarray(gt_anno["name"]) == "DontCare"]
    dt = np.asarray(dt_anno["bbox"], dtype=np.float64).reshape(-1, 4)
    if len(dt) == 0 or len(dc) == 0:
        return np.zeros((len(dt), len(dc)))
    lt = np.maximum(dt[:, None, :2], dc[None, :, :2])
    rb = np.minimum(dt[:, None, 2:], dc[None, :, 2:])
    inter = np.prod(np.clip(rb - lt, 0, None), axis=2)
    area = np.prod(np.clip(dt[:, 2:] - dt[:, :2], 0, None), axis=1)[:, None]
    return np.where(area > 0, inter / np.maximum(area, 1e-9), 0.0)


def camera_boxes_upright(boxes_cam: np.ndarray) -> np.ndarray:
    """KITTI camera-frame boxes ``[x, y (bottom), z, l, w, h, ry]`` as ``[x, y, z (center),
    dx, dy, dz, heading]`` boxes in the frame ``x' = z, y' = -x, z' = -y``.

    The map only permutes and flips the camera axes, so it is rigid: IoUs computed on its
    output equal the devkit's, which intersects boxes in the camera frame. Converting the
    labels to the LiDAR frame instead keeps each box upright about the LiDAR's z axis,
    while the camera frame is tilted from it by a fraction of a degree; that nudges small
    boxes near the IoU threshold across it.
    """
    b = np.asarray(boxes_cam, dtype=np.float64).reshape(-1, 7)
    x, y, z, length, width, height, ry = b.T
    return np.stack([z, -x, -y + height / 2, length, width, height, -ry - np.pi / 2], axis=1)


def _frame_overlaps(dt_anno: dict, gt_anno: dict, metric: str) -> np.ndarray:
    if metric == "2d":
        out = iou_2d(np.asarray(dt_anno["bbox"]).reshape(-1, 4), np.asarray(gt_anno["bbox"]).reshape(-1, 4))
        out[:, np.asarray(gt_anno["name"]) == "DontCare"] = 0.0
        return out
    if "boxes_camera" in dt_anno and "boxes_camera" in gt_anno:     # as the devkit: camera frame
        dt = camera_boxes_upright(dt_anno["boxes_camera"])
        gt = camera_boxes_upright(gt_anno["boxes_camera"])
    else:
        dt = np.asarray(dt_anno["boxes_lidar"], dtype=np.float64).reshape(-1, 7)
        gt = np.asarray(gt_anno["boxes_lidar"], dtype=np.float64).reshape(-1, 7)
    out = np.zeros((len(dt), len(gt)))
    real = ~np.isnan(gt).any(axis=1)                     # DontCare rows have no box
    if len(dt) and real.any():
        iou_fn = iou_3d if metric == "3d" else iou_bev
        out[:, real] = iou_fn(dt, gt[real])
    return out


def kitti_eval(
    gt_annos: Sequence[dict],
    dt_annos: Sequence[dict],
    classes: Sequence[str] = ("Car", "Pedestrian", "Cyclist"),
    metrics: Sequence[str] = ("bev", "3d"),
    min_overlaps: Optional[Dict[str, float]] = None,
    interpolation: str = "official",
    warn_small: bool = True,
) -> Dict[str, Dict[str, Dict[str, Dict[str, float]]]]:
    """KITTI 3D-detection AP with the official protocol.

    Args:
        gt_annos: per-frame dicts from :meth:`KITTIDataset.get_annotation` (keys
            ``name, bbox, truncated, occluded, boxes_lidar``).
        dt_annos: per-frame dicts with ``name (N,)``, ``bbox (N, 4)`` (the 3D box
            projected into the image), ``score (N,)``, ``boxes_lidar (N, 7)``.
        classes: class names.
        metrics: any of ``"2d"`` (image boxes; needs only ``bbox`` in ``dt_annos``),
            ``"bev"``, ``"3d"``.
        min_overlaps: per-class IoU threshold (default Car 0.7, others 0.5).
        interpolation: ``"official"`` samples precision at the devkit's 41 score
            thresholds, chosen as recall advances in steps of 1/40 — which assumes
            many GT boxes: with fewer than ~40 per class it under-reports badly (3
            perfectly detected cars score 5 AP). ``"exact"`` interpolates the PR
            curve at the true recall positions (the R11/R40 definitions), matching
            the official numbers on full splits and staying correct on tiny ones
            (unit tests, overfit checks). Report official numbers.

    Returns:
        ``results[metric][class][difficulty] = {"R11": ap, "R40": ap, "num_gt": n}``
        with AP in percent.
    """
    if len(gt_annos) != len(dt_annos):
        raise ValueError("gt_annos and dt_annos must have the same number of frames")
    min_overlaps = {**DEFAULT_IOU_THRESHOLDS, **(min_overlaps or {})}

    results: Dict = {}
    for metric in metrics:
        overlaps = [_frame_overlaps(dt, gt, metric) for dt, gt in zip(dt_annos, gt_annos)]
        dc_overlaps = [_dontcare_overlaps(dt, gt) if metric == "2d" else None for dt, gt in zip(dt_annos, gt_annos)]
        scores = [np.asarray(dt["score"], dtype=np.float64).reshape(-1) for dt in dt_annos]
        results[metric] = {}
        for cls in classes:
            min_ov = min_overlaps.get(cls, 0.5)
            cands = [[np.nonzero(ov[:, i] > min_ov)[0] for i in range(ov.shape[1])] for ov in overlaps]
            results[metric][cls] = {}
            for d, diff in enumerate(DIFFICULTIES):
                frames, total_gt, tp_scores = [], 0, []
                for f, (gt, dt) in enumerate(zip(gt_annos, dt_annos)):
                    num_valid, ign_gt, ign_dt = _clean_data(gt, dt, cls, d)
                    total_gt += num_valid
                    if not ((ign_gt != -1).any() or (ign_dt == 0).any()):
                        continue                      # frame cannot add a TP, FP or FN
                    frames.append((overlaps[f], scores[f], ign_gt, ign_dt, cands[f], dc_overlaps[f], min_ov))
                    tp_scores += _compute_statistics(*frames[-1][:6], min_overlap=min_ov)[3]
                entry = {"R11": 0.0, "R40": 0.0, "num_gt": total_gt}
                if interpolation == "exact" and total_gt > 0 and tp_scores:
                    prec, rec = _exact_precision_recall(frames, total_gt, tp_scores)
                    entry["R11"] = _interpolated_ap(prec, rec, np.linspace(0, 1, 11))
                    entry["R40"] = _interpolated_ap(prec, rec, np.linspace(1 / 40, 1, 40))
                elif total_gt > 0 and tp_scores:
                    if warn_small and total_gt < N_SAMPLE_PTS - 1:
                        print(f"[kitti_eval] {cls}/{diff}: only {total_gt} GT boxes; official sampling "
                              f"under-reports below 40 - use interpolation='exact' for small sets")
                    thresholds = _get_thresholds(np.array(tp_scores), total_gt)
                    precision = np.zeros(N_SAMPLE_PTS)
                    for k, t in enumerate(thresholds):
                        tp = fp = 0
                        for fr in frames:
                            a, b, _, _ = _compute_statistics(*fr[:6], min_overlap=fr[6], thresh=t, compute_fp=True)
                            tp, fp = tp + a, fp + b
                        precision[k] = tp / max(tp + fp, 1)
                    for k in range(len(thresholds)):
                        precision[k] = precision[k:].max()
                    entry["R11"] = float(precision[0::4].sum() / 11 * 100)
                    entry["R40"] = float(precision[1:].sum() / 40 * 100)
                results[metric][cls][diff] = entry
    return results


def format_kitti_results(results: dict, recall: str = "R40") -> str:
    """Markdown table: one row per (metric, class), Easy / Moderate / Hard columns."""
    lines = [f"| Metric | Class | Easy | Moderate | Hard |   ({recall})", "|---|---|---|---|---|"]
    for metric, per_cls in results.items():
        mod = []
        for cls, per_diff in per_cls.items():
            vals = [per_diff[d][recall] for d in DIFFICULTIES]
            mod.append(per_diff["moderate"][recall])
            lines.append(f"| {metric.upper()} | {cls} | " + " | ".join(f"{v:.2f}" for v in vals) + " |")
        if mod:
            lines.append(f"| {metric.upper()} | **mAP (Mod.)** | | **{np.mean(mod):.2f}** | |")
    return "\n".join(lines)
