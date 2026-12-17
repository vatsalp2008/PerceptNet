"""Held-out splits made of whole drives (ADR-009).

KITTI's object benchmark is a random permutation of frames from raw recordings ("drives"), so
neighbouring frames of one drive are near-duplicates. A held-out split carved frame by frame
would leak; it has to take whole drives. The devkit (``devkit_object.zip``) maps every training
frame to its drive: frame ``i`` is line ``train_rand[i]`` (1-based) of ``train_mapping.txt``,
which reads ``<date> <drive> <raw frame>``.

:func:`select_drives` picks a subset of drives whose share of frames and of each class's
objects is as close as possible to a target fraction, so that the held-out split looks like the
rest of the training data, with extra weight on the rare classes.
"""

from __future__ import annotations

import random
from collections import Counter
from pathlib import Path
from typing import Callable, Dict, Iterable, List, Mapping, Optional, Sequence, Set

# KITTI's Moderate difficulty: 2D box at least 25 px tall, at most partly occluded, at most 30%
# truncated (devkit evaluate_object.cpp; Easy objects are Moderate too).
MODERATE = {"min_height": 25.0, "max_occlusion": 1, "max_truncation": 0.30}

# What the selection balances, with weights favouring the rare classes.
DEFAULT_KEYS = ("frames", "Car", "Pedestrian", "Cyclist", "mod_Pedestrian", "mod_Cyclist")
DEFAULT_WEIGHTS = (1.0, 1.0, 2.0, 3.0, 2.0, 3.0)


def load_frame_drives(mapping_dir) -> List[str]:
    """Drive name of every object-benchmark training frame, indexed by frame number."""
    mapping_dir = Path(mapping_dir)
    rows = [line.split() for line in (mapping_dir / "train_mapping.txt").read_text().strip().splitlines()]
    order = [int(x) for x in (mapping_dir / "train_rand.txt").read_text().replace("\n", ",").split(",")
             if x.strip()]
    if len(order) != len(rows):
        raise ValueError(f"train_rand.txt has {len(order)} entries, train_mapping.txt {len(rows)} rows")
    return [rows[r - 1][1] for r in order]


def is_moderate(height_px: float, occlusion: int, truncation: float) -> bool:
    return (height_px >= MODERATE["min_height"] and occlusion <= MODERATE["max_occlusion"]
            and truncation <= MODERATE["max_truncation"])


def drive_statistics(frame_ids: Iterable[str], frame_drives: Sequence[str],
                     objects: Mapping[str, Iterable[tuple]], classes=("Car", "Pedestrian", "Cyclist")
                     ) -> Dict[str, Counter]:
    """Per drive: number of frames and, per class, objects of any difficulty and Moderate ones.

    ``objects[frame_id]`` holds ``(class, height_px, occlusion, truncation)`` tuples.
    """
    stats: Dict[str, Counter] = {}
    for fid in frame_ids:
        c = stats.setdefault(frame_drives[int(fid)], Counter())
        c["frames"] += 1
        for cls, height, occlusion, truncation in objects.get(fid, ()):
            if cls in classes:
                c[cls] += 1
                if is_moderate(height, occlusion, truncation):
                    c[f"mod_{cls}"] += 1
    return stats


def drive_date(drive: str) -> str:
    return drive[:10]                      # 2011_09_26_drive_0005_sync -> 2011_09_26


def select_drives(stats: Mapping[str, Counter], fraction: float = 0.2, tolerance: float = 0.02,
                  seed: int = 0, restarts: int = 200, keys: Sequence[str] = DEFAULT_KEYS,
                  weights: Sequence[float] = DEFAULT_WEIGHTS, min_counts: Mapping[str, int] = None,
                  prefer: Iterable[str] = (), prefer_weight: float = 1e-3,
                  group: Optional[Callable[[str], str]] = drive_date) -> Set[str]:
    """Drives whose shares of ``keys`` come closest to ``fraction`` (weighted squared error).

    Hard constraints: the share of frames lies within ``fraction ± tolerance``, every group
    (``group(drive)``: KITTI's recording date by default; a nuScenes scene's location; None for
    no such constraint) appears among the chosen drives, and ``min_counts`` (e.g.
    ``{"mod_Cyclist": 90}``) are met. ``prefer`` drives earn a small bonus (``prefer_weight`` times the squared share of their
    frames left out). Random greedy starts, each refined by add / remove / swap moves until none
    improves; the result depends only on ``seed``.
    """
    drives = sorted(stats)
    if not drives:
        raise ValueError("no drives")
    min_counts = dict(min_counts or {})
    prefer = set(prefer) & set(drives)
    tracked = list(keys) + [k for k in min_counts if k not in keys]     # min-count keys ride along
    w = list(weights) + [0.0] * (len(tracked) - len(keys))
    totals = [float(sum(stats[d][k] for d in drives)) or 1.0 for k in tracked]
    vec = {d: [float(stats[d][k]) for k in tracked] for d in drives}
    pref_frames = float(sum(stats[d]["frames"] for d in prefer)) or 1.0
    group = group or (lambda _d: "")
    dates = {group(d) for d in drives}
    fi = tracked.index("frames")
    lo, hi = fraction - tolerance, fraction + tolerance
    need = [(tracked.index(k), float(n)) for k, n in min_counts.items()]

    def violation(sums, chosen):
        """0 when every hard constraint holds; grows with how far the subset is from them."""
        share = sums[fi] / totals[fi]
        v = max(0.0, lo - share, share - hi) / tolerance
        v += len(dates - {group(d) for d in chosen})
        v += sum(max(0.0, n - sums[i]) / n for i, n in need if n > 0)
        return v

    def score(sums, chosen):
        err = sum(wk * (s / t - fraction) ** 2 for wk, s, t in zip(w, sums, totals))
        if prefer:
            missed = sum(stats[d]["frames"] for d in prefer - chosen) / pref_frames
            err += prefer_weight * missed ** 2
        return err + 10.0 * violation(sums, chosen)        # infeasible subsets always score worse

    rng = random.Random(seed)
    best, best_err = None, float("inf")
    for _ in range(restarts):
        order = drives[:]
        rng.shuffle(order)
        chosen: Set[str] = set()
        sums = [0.0] * len(tracked)
        for d in order:                                    # greedy fill up to the target share
            if (sums[fi] + vec[d][fi]) / totals[fi] <= fraction:
                chosen.add(d)
                sums = [s + v for s, v in zip(sums, vec[d])]
        err = score(sums, chosen)
        improved = True
        while improved:                                    # local search: best single move
            improved = False
            move, move_err = None, err
            outside = [d for d in drives if d not in chosen]
            candidates = [(None, u) for u in outside] + [(s, None) for s in sorted(chosen)] + \
                         [(s, u) for s in sorted(chosen) for u in outside]
            for s, u in candidates:
                new = sums
                if s is not None:
                    new = [a - b for a, b in zip(new, vec[s])]
                if u is not None:
                    new = [a + b for a, b in zip(new, vec[u])]
                trial = (chosen - {s}) | ({u} if u else set())
                e = score(new, trial)
                if e < move_err - 1e-15:
                    move, move_err = (s, u, new), e
            if move is not None:
                s, u, sums = move
                chosen = (chosen - {s}) | ({u} if u else set())
                err, improved = move_err, True
        if violation(sums, chosen) == 0.0 and err < best_err:
            best, best_err = set(chosen), err
    if best is None:
        raise RuntimeError(f"no drive subset meets the constraints (fraction {fraction} ± {tolerance}, "
                           f"all dates, {min_counts}); try a larger fraction or tolerance")
    return best


def shares(stats: Mapping[str, Counter], chosen: Iterable[str], keys: Sequence[str] = DEFAULT_KEYS
           ) -> Dict[str, float]:
    """Share of each key's total that the chosen drives hold."""
    chosen = set(chosen)
    out = {}
    for k in keys:
        total = sum(c[k] for c in stats.values())
        out[k] = sum(stats[d][k] for d in chosen) / total if total else 0.0
    return out


def cross_fit(fold_ids: Sequence[Sequence[str]], models: Sequence, frame_ids: Iterable[str]) -> Dict[str, object]:
    """Cross-fitting (A6, A8): per frame id, the model of the *other* fold. ``fold_ids[k]`` holds the
    frames ``models[k]`` was fine-tuned on; every frame in ``frame_ids`` must lie in exactly one
    fold, so no frame meets the model that memorized it."""
    if len(fold_ids) != 2 or len(models) != 2:
        raise ValueError("cross-fitting takes two folds and two models")
    a, b = set(fold_ids[0]), set(fold_ids[1])
    if a & b:
        raise ValueError(f"{len(a & b)} frames lie in both folds")
    missing = set(frame_ids) - a - b
    if missing:
        raise ValueError(f"{len(missing)} training frames lie in neither fold, e.g. {sorted(missing)[:3]}")
    return {**{f: models[1] for f in a}, **{f: models[0] for f in b}}
