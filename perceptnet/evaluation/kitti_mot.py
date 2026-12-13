"""KITTI 3D multi-object-tracking evaluation, following AB3DMOT's protocol.

A port of ``scripts/KITTI/evaluate.py`` from AB3DMOT (Weng et al., 2020), the
standard 3D extension of the KITTI tracking devkit, so tracking numbers are
comparable with published ones. Per class (car, pedestrian, cyclist):

* **Association**: Hungarian on ``1 - IoU_3d`` per frame; a pair is valid only at
  3D IoU >= ``min_overlap`` (0.25). Among assignments the solver first maximizes the
  number of valid pairs, then their total IoU (invalid pairs cost 1e9).
* **Ignored ground truth** (neither a miss nor a hit): truncation level >
  ``max_truncation`` (0), occlusion level > ``max_occlusion`` (2, i.e. "unknown"), or
  a neighbouring class (Van for car, Person_sitting for pedestrian).
* **Ignored tracker output** (never a false positive), when not matched: a
  neighbouring class, a 2D box no taller than ``min_height`` (25 px), or more than
  half of its 2D box inside a DontCare region.
* **Track scores**: a track's score is its mean over its frames; tracks below a
  score threshold are removed whole. The threshold is swept over 40 recall levels:
  ``sAMOTA``, ``AMOTA`` and ``AMOTP`` average over them, and MOTA, MOTP, ID switches
  and the rest are reported at the threshold with the best MOTA.
* **ID switches / fragmentations** are counted per GT trajectory as in the KITTI
  devkit (a switch needs the object tracked in both consecutive frames; ignored
  frames reset the history).
* ``MOTA = 1 - (FN + FP + IDS) / num_gt`` over non-ignored GT; ``MOTP`` is the mean
  3D IoU of matched pairs.

Faithfulness notes: like the reference, object types are matched by exact lower-case
name, so the tracking labels' ``Person`` rows (sitting people) are not loaded at all
for the pedestrian class; and true-positive counts include matched-but-ignored GT
(the reference's ``tp``), which only affects precision / recall.
"""

from __future__ import annotations

from collections import defaultdict
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np
from scipy.optimize import linear_sum_assignment

from perceptnet.geometry.iou import iou_3d

NEIGHBORS = {"car": ("van",), "pedestrian": ("person_sitting",)}
NUM_SAMPLE_PTS = 41
_MAX_COST = 1e9


def _overlap_on_a(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """``(A, B)`` intersection area / area of ``a`` for xyxy boxes (DontCare test)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])
    w, h = x2 - x1, y2 - y1
    inter = np.where((w > 0) & (h > 0), w * h, 0.0)
    area = ((a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1]))[:, None]
    return inter / np.maximum(area, 1e-12)


def get_thresholds(scores, num_gt: int, num_sample_pts: int = NUM_SAMPLE_PTS):
    """Score thresholds at evenly spaced recall levels (AB3DMOT ``getThresholds``)."""
    scores = np.sort(np.asarray(scores, dtype=np.float64))[::-1]
    current_recall = 0.0
    thresholds, recalls = [], []
    for i, score in enumerate(scores):
        l_recall = (i + 1) / float(num_gt)
        r_recall = (i + 2) / float(num_gt) if i < len(scores) - 1 else l_recall
        if (r_recall - current_recall) < (current_recall - l_recall) and i < len(scores) - 1:
            continue
        thresholds.append(float(score))
        recalls.append(current_recall)
        current_recall += 1.0 / (num_sample_pts - 1.0)
    return thresholds[1:], recalls[1:]


class _Frame:
    """One frame of one class, with everything that does not depend on the threshold."""

    __slots__ = ("gt_ids", "gt_ign", "trk_ids", "trk_ign", "iou", "trk_seq_idx")

    def __init__(self, gt: dict, trk: dict, cls: str, max_truncation, max_occlusion, min_height):
        neighbors = NEIGHBORS.get(cls, ())
        types = np.asarray(gt.get("types", []), dtype=object).reshape(-1)
        ids = np.asarray(gt.get("ids", []), dtype=np.int64).reshape(-1)
        keep = np.array([t == cls or t in neighbors for t in types], dtype=bool).reshape(-1) & (ids >= 0)
        dc = np.array([t == "dontcare" for t in types], dtype=bool).reshape(-1)
        bbox = np.asarray(gt.get("bbox", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)
        boxes = np.asarray(gt.get("boxes", np.zeros((0, 7))), dtype=np.float64).reshape(-1, 7)
        trunc = np.asarray(gt.get("truncation", np.zeros(len(ids))), dtype=np.int64).reshape(-1)
        occ = np.asarray(gt.get("occlusion", np.zeros(len(ids))), dtype=np.int64).reshape(-1)
        self.gt_ids = ids[keep]
        self.gt_ign = (occ[keep] > max_occlusion) | (trunc[keep] > max_truncation) | \
            np.array([t in neighbors for t in types[keep]], dtype=bool).reshape(-1)
        gt_boxes = boxes[keep]
        dc_boxes = bbox[dc]

        ttypes = np.asarray(trk.get("types", []), dtype=object).reshape(-1)
        tsel = np.array([t == cls or t in neighbors for t in ttypes], dtype=bool).reshape(-1)
        self.trk_seq_idx = np.nonzero(tsel)[0]            # rows of this frame's tracker output
        self.trk_ids = np.asarray(trk.get("ids", []), dtype=np.int64).reshape(-1)[tsel]
        tbbox = np.asarray(trk.get("bbox", np.zeros((0, 4))), dtype=np.float64).reshape(-1, 4)[tsel]
        tboxes = np.asarray(trk.get("boxes", np.zeros((0, 7))), dtype=np.float64).reshape(-1, 7)[tsel]
        height = np.abs(tbbox[:, 3] - tbbox[:, 1])
        in_dc = (_overlap_on_a(tbbox, dc_boxes) > 0.5).any(axis=1) if len(dc_boxes) else np.zeros(len(tbbox), bool)
        self.trk_ign = np.array([t in neighbors for t in ttypes[tsel]], dtype=bool).reshape(-1) | \
            (height <= min_height) | in_dc
        if len(gt_boxes) and len(tboxes):
            self.iou = iou_3d(gt_boxes, tboxes)
        else:
            self.iou = np.zeros((len(gt_boxes), len(tboxes)))


def _sequence_track_scores(trk_frames: Sequence[dict], cls: str) -> Dict[int, float]:
    neighbors = NEIGHBORS.get(cls, ())
    acc = defaultdict(list)
    for trk in trk_frames:
        for tid, typ, s in zip(np.asarray(trk.get("ids", []), dtype=np.int64).reshape(-1),
                               np.asarray(trk.get("types", []), dtype=object).reshape(-1),
                               np.asarray(trk.get("scores", []), dtype=np.float64).reshape(-1)):
            if typ == cls or typ in neighbors:
                acc[int(tid)].append(float(s))
    return {tid: sum(v) / len(v) for tid, v in acc.items()}


def _clear_mot(seqs: List[List[_Frame]], avg_scores: List[Dict[int, float]], n_gt_trajectories: int,
               min_overlap: float, threshold: float, recall_thres: float) -> dict:
    """One pass of AB3DMOT's ``compute3rdPartyMetrics`` at a track-score threshold."""
    n_gt = tp = fn = fp = 0
    total_iou = 0.0
    tp_scores: List[float] = []
    id_switches = fragments = 0
    MT = PT = ML = 0
    n_ignored_tr_total = 0
    num_frames = 0
    for frames, avg in zip(seqs, avg_scores):
        seq_traj: Dict[int, List[int]] = defaultdict(list)
        seq_ign: Dict[int, List[bool]] = defaultdict(list)
        for fr in frames:
            num_frames += 1
            tkeep = np.array([avg[int(t)] >= threshold for t in fr.trk_ids], dtype=bool).reshape(-1)
            t_ids, t_ign = fr.trk_ids[tkeep], fr.trk_ign[tkeep]
            t_scores = np.array([avg[int(t)] for t in t_ids], dtype=np.float64)
            iou = fr.iou[:, tkeep]
            M, N = len(fr.gt_ids), len(t_ids)
            n_gt += M

            gt_tracker = np.full(M, -1, dtype=np.int64)        # matched tracker id per GT
            trk_valid = np.zeros(N, dtype=bool)
            gt_iou = np.zeros(M)
            n_assoc = 0
            if M and N:
                cost = np.where(iou >= min_overlap, 1.0 - iou, _MAX_COST)
                rows, cols = linear_sum_assignment(cost)
                n_assoc = len(rows)
                for r, c in zip(rows, cols):
                    if cost[r, c] < _MAX_COST:
                        gt_tracker[r] = t_ids[c]
                        trk_valid[c] = True
                        gt_iou[r] = iou[r, c]
                        total_iou += iou[r, c]
                        tp += 1
                        tp_scores.append(float(t_scores[c]))
                    else:
                        fn += 1
            for i, gid in enumerate(fr.gt_ids):
                seq_traj[int(gid)].append(int(gt_tracker[i]))
                seq_ign[int(gid)].append(False)

            # unmatched tracker output that is ignored (neighbour class, small, DontCare)
            ign_trk = t_ign & ~trk_valid
            n_ignored_tracker = int(ign_trk.sum())
            ignored_trk_ids = set(int(t) for t in t_ids[ign_trk])

            ignored_fn = n_ignored_tp = n_ignored_pairs = 0
            for i, gid in enumerate(fr.gt_ids):
                if not fr.gt_ign[i]:
                    continue
                seq_ign[int(gid)][-1] = True
                if gt_tracker[i] < 0:
                    ignored_fn += 1
                else:
                    n_ignored_tp += 1
                    if int(gt_tracker[i]) in ignored_trk_ids:
                        n_ignored_pairs += 1
            frame_tp = int(trk_valid.sum()) - n_ignored_tp
            n_gt -= ignored_fn + n_ignored_tp
            fn += M - n_assoc - ignored_fn
            fp += N - frame_tp - n_ignored_tracker - n_ignored_tp + n_ignored_pairs

        # trajectory statistics: MT/PT/ML, ID switches, fragmentations
        for g, ign_g in zip(seq_traj.values(), seq_ign.values()):
            if all(ign_g):
                n_ignored_tr_total += 1
                continue
            if all(t == -1 for t in g):
                ML += 1
                continue
            last_id = g[0]
            tracked = 1 if g[0] >= 0 else 0
            f = 0
            for f in range(1, len(g)):
                if ign_g[f]:
                    last_id = -1
                    continue
                if last_id != g[f] and last_id != -1 and g[f] != -1 and g[f - 1] != -1:
                    id_switches += 1
                if f < len(g) - 1 and g[f - 1] != g[f] and last_id != -1 and g[f] != -1 and g[f + 1] != -1:
                    fragments += 1
                if g[f] != -1:
                    tracked += 1
                    last_id = g[f]
            if len(g) > 1 and g[f - 1] != g[f] and last_id != -1 and g[f] != -1 and not ign_g[f]:
                fragments += 1
            ratio = tracked / float(len(g) - sum(ign_g))
            if ratio > 0.8:
                MT += 1
            elif ratio < 0.2:
                ML += 1
            else:
                PT += 1

    n_traj = n_gt_trajectories - n_ignored_tr_total
    recall = tp / float(tp + fn) if (tp + fn) and (fp + tp) else 0.0
    precision = tp / float(fp + tp) if (tp + fn) and (fp + tp) else 0.0
    if n_gt == 0:
        mota = moda = smota = float("-inf")
    else:
        mota = 1.0 - (fn + fp + id_switches) / float(n_gt)
        moda = 1.0 - (fn + fp) / float(n_gt)
        smota = min(1.0, max(0.0, 1.0 - (fn + fp + id_switches - (1.0 - recall_thres) * n_gt)
                             / float(recall_thres * n_gt)))
    return {
        "MOTA": mota, "MODA": moda, "sMOTA": smota,
        "MOTP": total_iou / tp if tp else 0.0,
        "IDS": id_switches, "FRAG": fragments,
        "MT": MT / n_traj if n_traj > 0 else 0.0, "PT": PT / n_traj if n_traj > 0 else 0.0,
        "ML": ML / n_traj if n_traj > 0 else 0.0,
        "recall": recall, "precision": precision,
        "F1": 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0,
        "TP": tp, "FP": fp, "FN": fn, "num_gt": n_gt,
        "FAR": fp / float(num_frames) if num_frames else 0.0,
        "_tp_scores": tp_scores, "_num_gt_incl_ignored_tp": tp + fn,
    }


def eval_kitti_mot(
    gt_seqs: Sequence[Sequence[dict]],
    trk_seqs: Sequence[Sequence[dict]],
    cls: str,
    min_overlap: float = 0.25,
    max_truncation: int = 0,
    max_occlusion: int = 2,
    min_height: float = 25.0,
) -> dict:
    """Evaluate one class over several sequences (AB3DMOT's KITTI 3D MOT protocol).

    Args:
        gt_seqs: per sequence, per frame: ``ids, types`` (lower case, DontCare rows
            included), ``truncation, occlusion`` (integer levels), ``bbox (M, 4)``,
            ``boxes (M, 7)`` — e.g. :meth:`KittiTrackingSequence.annotations`.
        trk_seqs: per sequence, per frame: ``ids, types, bbox (N, 4)`` (the box's 2D
            projection), ``boxes (N, 7)`` (same frame as the GT boxes), ``scores``.
        cls: ``"car"``, ``"pedestrian"`` or ``"cyclist"``.

    Returns ``sAMOTA, AMOTA, AMOTP`` (averaged over recall) and, at the best-MOTA
    track-score threshold, ``MOTA, MOTP, MODA, IDS, FRAG, MT, PT, ML, recall,
    precision, F1, TP, FP, FN, num_gt, FAR, best_threshold``. Ratios are in [0, 1].
    """
    seqs, avg_scores, n_trajs = _prepare(gt_seqs, trk_seqs, cls.lower(), max_truncation, max_occlusion, min_height)
    n_traj = sum(n_trajs)
    base = _clear_mot(seqs, avg_scores, n_traj, min_overlap, -10000.0, 1.0)
    thresholds, recalls = get_thresholds(base["_tp_scores"], max(base["_num_gt_incl_ignored_tp"], 1))
    sums = {"sMOTA": 0.0, "MOTA": 0.0, "MOTP": 0.0}
    best_mota, best_threshold = 0.0, -10000.0
    for thr, rec in zip(thresholds, recalls):
        m = _clear_mot(seqs, avg_scores, n_traj, min_overlap, thr, rec)
        for k in sums:
            sums[k] += m[k]
        if m["MOTA"] > best_mota:
            best_mota, best_threshold = m["MOTA"], thr
    final = _clear_mot(seqs, avg_scores, n_traj, min_overlap, best_threshold, 1.0)
    out = {k: v for k, v in final.items() if not k.startswith("_") and k != "sMOTA"}
    out.update({
        "sAMOTA": sums["sMOTA"] / (NUM_SAMPLE_PTS - 1),
        "AMOTA": sums["MOTA"] / (NUM_SAMPLE_PTS - 1),
        "AMOTP": sums["MOTP"] / (NUM_SAMPLE_PTS - 1),
        "best_threshold": best_threshold,
        "num_gt_trajectories": n_traj,
    })
    return out


def _prepare(gt_seqs, trk_seqs, cls, max_truncation, max_occlusion, min_height):
    """Frames, mean track scores and the number of GT trajectories, per sequence."""
    if len(gt_seqs) != len(trk_seqs):
        raise ValueError("gt_seqs and trk_seqs must have the same number of sequences")
    seqs, avg_scores, n_trajs = [], [], []
    for gt_frames, trk_frames in zip(gt_seqs, trk_seqs):
        if len(gt_frames) != len(trk_frames):
            raise ValueError("every sequence needs tracker output for each GT frame (empty is fine)")
        frames = [_Frame(g, t, cls, max_truncation, max_occlusion, min_height) for g, t in zip(gt_frames, trk_frames)]
        seqs.append(frames)
        avg_scores.append(_sequence_track_scores(trk_frames, cls))
        n_trajs.append(len({int(i) for fr in frames for i in fr.gt_ids}))
    return seqs, avg_scores, n_trajs


def errors_per_sequence(
    gt_seqs: Sequence[Sequence[dict]],
    trk_seqs: Sequence[Sequence[dict]],
    cls: str,
    threshold: float,
    min_overlap: float = 0.25,
    max_truncation: int = 0,
    max_occlusion: int = 2,
    min_height: float = 25.0,
) -> List[dict]:
    """Per sequence, the counts behind MOTA at one track-score threshold: ``num_gt, TP, FP, FN, IDS``.

    With the ``best_threshold`` of :func:`eval_kitti_mot` over the same sequences they add up to
    its counts, so they show where a pooled MOTA's errors are, including the false positives in
    sequences without the class (whose MOTA alone is undefined).
    """
    seqs, avg_scores, n_trajs = _prepare(gt_seqs, trk_seqs, cls.lower(), max_truncation, max_occlusion, min_height)
    out = []
    for frames, avg, n_traj in zip(seqs, avg_scores, n_trajs):
        m = _clear_mot([frames], [avg], n_traj, min_overlap, threshold, 1.0)
        out.append({k: m[k] for k in ("num_gt", "TP", "FP", "FN", "IDS")})
    return out


def prepare_sequences(
    gt_seqs: Sequence[Sequence[dict]],
    trk_seqs: Sequence[Sequence[dict]],
    cls: str,
    max_truncation: int = 0,
    max_occlusion: int = 2,
    min_height: float = 25.0,
) -> tuple:
    """The matching work behind :func:`errors_per_sequence` (ignore flags, 3D IoUs), done once, for
    scoring many subsets of the same tracker output with :func:`errors_with_rows`."""
    seqs, _, n_trajs = _prepare(gt_seqs, trk_seqs, cls.lower(), max_truncation, max_occlusion, min_height)
    return seqs, n_trajs


def _rows(fr: _Frame, keep: np.ndarray) -> _Frame:
    sel = np.asarray(keep, dtype=bool)[fr.trk_seq_idx]
    out = object.__new__(_Frame)
    out.gt_ids, out.gt_ign = fr.gt_ids, fr.gt_ign
    out.trk_ids, out.trk_ign, out.trk_seq_idx = fr.trk_ids[sel], fr.trk_ign[sel], fr.trk_seq_idx[sel]
    out.iou = fr.iou[:, sel]
    return out


def errors_with_rows(prepared: tuple, keep: Sequence[Sequence[np.ndarray]], min_overlap: float = 0.25) -> List[dict]:
    """Per sequence ``num_gt, TP, FP, FN, IDS`` of the tracker output with only some rows kept and no
    score threshold: what a live publisher outputs (``perceptnet/tracking/publish.py``).

    ``keep`` holds, per sequence and frame, a boolean mask over that frame's tracker rows (all
    classes, as given to :func:`prepare_sequences`). The result equals :func:`errors_per_sequence`
    of the filtered output at a threshold of ``-inf``: every per-row quantity (ignore flags, the
    IoU column) is the row's own, so filtering rows and filtering prepared columns agree.
    """
    seqs, n_trajs = prepared
    out = []
    for frames, masks, n_traj in zip(seqs, keep, n_trajs):
        sub = [_rows(fr, m) for fr, m in zip(frames, masks)]
        avg = {int(t): 0.0 for fr in sub for t in fr.trk_ids}
        m = _clear_mot([sub], [avg], n_traj, min_overlap, float("-inf"), 1.0)
        out.append({k: m[k] for k in ("num_gt", "TP", "FP", "FN", "IDS")})
    return out


def format_mot_table(results: Dict[str, dict]) -> str:
    """Markdown table of :func:`eval_kitti_mot` results keyed by class."""
    lines = ["| Class | sAMOTA | AMOTA | AMOTP | MOTA | MOTP | IDS | FRAG | MT | ML | Recall | Prec. |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for c, m in results.items():
        lines.append(
            f"| {c} | {m['sAMOTA'] * 100:.2f} | {m['AMOTA'] * 100:.2f} | {m['AMOTP'] * 100:.2f} | "
            f"{m['MOTA'] * 100:.2f} | {m['MOTP'] * 100:.2f} | {m['IDS']} | {m['FRAG']} | "
            f"{m['MT'] * 100:.1f} | {m['ML'] * 100:.1f} | {m['recall'] * 100:.1f} | {m['precision'] * 100:.1f} |")
    return "\n".join(lines)


def write_kitti_tracking_file(path, frames: Sequence[dict], calib) -> None:
    """Tracker output of one sequence in KITTI tracking format (one ``<seq>.txt``):
    ``frame id type trunc occ alpha x1 y1 x2 y2 h w l x y z ry score`` (camera frame),
    readable by AB3DMOT's ``evaluate.py`` for an independent check."""
    from perceptnet.data.calibration import boxes_lidar_to_camera

    lines = []
    for f, trk in enumerate(frames):
        boxes = np.asarray(trk.get("boxes", np.zeros((0, 7))), dtype=np.float64).reshape(-1, 7)
        if not len(boxes):
            continue
        cam = boxes_lidar_to_camera(boxes, calib)
        for i in range(len(boxes)):
            x, y, z, l, w, h, ry = cam[i]
            alpha = -np.arctan2(-boxes[i, 1], boxes[i, 0]) + ry
            x1, y1, x2, y2 = np.asarray(trk["bbox"][i], dtype=np.float64)
            typ = str(trk["types"][i]).capitalize()
            lines.append(f"{f} {int(trk['ids'][i])} {typ} 0 0 {alpha:.4f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
                         f"{h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {ry:.4f} {float(trk['scores'][i]):.6f}")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))
