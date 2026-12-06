"""Paired drive-level bootstrap of KITTI AP differences (ADR-009's decision rule).

Two recipes are compared on the dev split, each with one run per seed. Frames of one drive
are near-duplicates, so dev is resampled by drive: draw drives with replacement and take all
their frames. The same draw is used for both arms, which makes the bootstrap paired. Each arm's
AP in a draw is the mean over its seeds. The interval of the difference is the decision
statistic.

Recomputing the official AP for every draw would take hours. Instead each run's detections
are matched once, frame by frame, at the score thresholds the official protocol picks on the
whole dev split (``frame_statistics``, the devkit's greedy matching). A draw then sums those
per-frame counts and computes AP as the devkit does (``ap_from_counts``). On the full sample
this is the official number exactly. On resamples it keeps the full sample's thresholds, the
usual approximation.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

from perceptnet.evaluation.kitti_eval import (DEFAULT_IOU_THRESHOLDS, DIFFICULTIES, N_SAMPLE_PTS, _clean_data,
                                              _compute_statistics, _frame_overlaps, _get_thresholds)


def frame_statistics(gt_annos: Sequence[dict], dt_annos: Sequence[dict], cls: str, difficulty: str = "moderate",
                     metric: str = "3d", min_overlap: Optional[float] = None) -> Dict[str, np.ndarray]:
    """Per-frame true / false positives at the official score thresholds of the whole set:
    ``{thresholds (K,), tp (F, K), fp (F, K), num_gt (F,)}``."""
    d = DIFFICULTIES.index(difficulty)
    min_ov = DEFAULT_IOU_THRESHOLDS.get(cls, 0.5) if min_overlap is None else min_overlap
    per_frame, num_gt, tp_scores = [], np.zeros(len(gt_annos)), []
    for f, (gt, dt) in enumerate(zip(gt_annos, dt_annos)):
        n_valid, ign_gt, ign_dt = _clean_data(gt, dt, cls, d)
        num_gt[f] = n_valid
        if not ((ign_gt != -1).any() or (ign_dt == 0).any()):
            per_frame.append(None)                    # cannot add a TP, FP or FN
            continue
        ov = _frame_overlaps(dt, gt, metric)
        scores = np.asarray(dt["score"], dtype=np.float64).reshape(-1)
        cands = [np.nonzero(ov[:, i] > min_ov)[0] for i in range(ov.shape[1])]
        per_frame.append((ov, scores, ign_gt, ign_dt, cands))
        tp_scores += _compute_statistics(ov, scores, ign_gt, ign_dt, cands, None, min_overlap=min_ov)[3]
    thresholds = np.asarray(_get_thresholds(np.array(tp_scores), int(num_gt.sum()))) if tp_scores else np.zeros(0)
    tp = np.zeros((len(gt_annos), len(thresholds)))
    fp = np.zeros_like(tp)
    for f, fr in enumerate(per_frame):
        if fr is None:
            continue
        for k, t in enumerate(thresholds):
            a, b, _, _ = _compute_statistics(*fr, None, min_overlap=min_ov, thresh=t, compute_fp=True)
            tp[f, k], fp[f, k] = a, b
    return {"thresholds": thresholds, "tp": tp, "fp": fp, "num_gt": num_gt}


def ap_from_counts(tp: np.ndarray, fp: np.ndarray, num_gt: float) -> float:
    """R40 AP (percent) from total TP / FP at the thresholds of :func:`frame_statistics`, as the
    devkit computes it: precision interpolated to the right, the k-th threshold standing for
    recall k/40. Exact on the sample the thresholds came from."""
    if num_gt <= 0 or tp.size == 0:
        return 0.0
    precision = np.zeros(N_SAMPLE_PTS)
    k = min(len(tp), N_SAMPLE_PTS)
    precision[:k] = tp[:k] / np.maximum(tp[:k] + fp[:k], 1)
    precision = np.maximum.accumulate(precision[::-1])[::-1]
    return float(precision[1:].sum() / 40 * 100)


def paired_bootstrap(stats_a: Sequence[dict], stats_b: Sequence[dict], groups: Sequence, n: int = 1000,
                     seed: int = 0, ci: float = 0.95) -> dict:
    """Bootstrap of AP(b) - AP(a) over resampled groups (drives). ``stats_*``: one
    :func:`frame_statistics` per seed of the arm, all over the same frames."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == g)[0] for g in range(len(uniq))]

    def arm_ap(stats, weights):
        aps = []
        for s in stats:
            tp, fp = weights @ s["tp"], weights @ s["fp"]
            aps.append(ap_from_counts(tp, fp, float(weights @ s["num_gt"])))
        return float(np.mean(aps))

    full = np.ones(len(groups))
    rng = np.random.default_rng(seed)
    diffs = np.empty(n)
    for i in range(n):
        picked = rng.integers(len(uniq), size=len(uniq))
        weights = np.zeros(len(groups))
        for g in picked:                              # frames of a drive drawn twice count twice
            weights[members[g]] += 1
        diffs[i] = arm_ap(stats_b, weights) - arm_ap(stats_a, weights)
    lo, hi = np.percentile(diffs, [50 * (1 - ci), 50 * (1 + ci)])
    a, b = arm_ap(stats_a, full), arm_ap(stats_b, full)
    return {"ap_a": a, "ap_b": b, "diff": b - a, "ci_low": float(lo), "ci_high": float(hi), "groups": len(uniq),
            "resamples": n}


def paired_bootstrap_classes(stats_a: Dict[str, Sequence[dict]], stats_b: Dict[str, Sequence[dict]], groups: Sequence,
                             n: int = 1000, seed: int = 0, ci: float = 0.95) -> Dict[str, dict]:
    """:func:`paired_bootstrap` for several classes on the same draws, plus their mean ("mAP")."""
    groups = np.asarray(groups)
    uniq, inv = np.unique(groups, return_inverse=True)
    members = [np.nonzero(inv == g)[0] for g in range(len(uniq))]
    classes = list(stats_a)

    def aps(stats, weights):
        return {c: float(np.mean([ap_from_counts(weights @ s["tp"], weights @ s["fp"], float(weights @ s["num_gt"]))
                                  for s in stats[c]])) for c in classes}

    rng = np.random.default_rng(seed)
    diffs = {c: np.empty(n) for c in classes + ["mAP"]}
    for i in range(n):
        weights = np.zeros(len(groups))
        for g in rng.integers(len(uniq), size=len(uniq)):
            weights[members[g]] += 1
        a, b = aps(stats_a, weights), aps(stats_b, weights)
        for c in classes:
            diffs[c][i] = b[c] - a[c]
        diffs["mAP"][i] = np.mean([b[c] - a[c] for c in classes])
    full = np.ones(len(groups))
    a, b = aps(stats_a, full), aps(stats_b, full)
    a["mAP"], b["mAP"] = float(np.mean(list(a.values()))), float(np.mean(list(b.values())))
    out = {}
    for c in classes + ["mAP"]:
        lo, hi = np.percentile(diffs[c], [50 * (1 - ci), 50 * (1 + ci)])
        out[c] = {"ap_a": a[c], "ap_b": b[c], "diff": b[c] - a[c], "ci_low": float(lo), "ci_high": float(hi)}
    return out
