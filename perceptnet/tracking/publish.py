"""Which tracks a live node publishes: AB3DMOT's track-score threshold, applied as tracks run.

AB3DMOT's MOTA (``perceptnet/evaluation/kitti_mot.py``) scores a track by the mean of its scores
over every frame it was reported in, coasted frames included, and keeps only tracks whose mean
reaches a per-class threshold; the evaluation picks that threshold afterwards, on the whole set.
A live node cannot look ahead, so :class:`TrackPublisher` keeps each track's mean over the frames
so far and publishes the track in frames where that mean reaches its class threshold. The
thresholds are chosen on the tuning sequences (``scripts/choose_publish_thresholds.py``), never on
val, and live in ``configs/tracking.yaml`` (:func:`perceptnet.tracking.tracker.load_publish_thresholds`).
"""

from __future__ import annotations

from typing import Dict, List, Optional


class TrackPublisher:
    """Filter each frame's reported tracks (:class:`~perceptnet.tracking.tracker.TrackState`, any
    object with ``id``, ``label`` and ``score``) by their running mean score.

    Args:
        thresholds: per label (class index) the score a track needs; labels without one are
            always published.
        forget_after: frames a track id may go unreported before its running mean is dropped
            (longer than any track survives a miss: ``max_age`` plus coasting).
        rule: ``"mean"`` compares the track's mean score so far (AB3DMOT's statistic, causal);
            ``"current"`` its score in this frame; ``"latch"`` the mean so far, and a track that
            reached its threshold once stays published, as AB3DMOT keeps a qualifying track whole.
    """

    RULES = ("mean", "current", "latch")

    def __init__(self, thresholds: Dict[int, float], forget_after: int = 10, rule: str = "mean"):
        if rule not in self.RULES:
            raise ValueError(f"rule must be one of {self.RULES}, got {rule!r}")
        self.rule = rule
        self.thresholds = {int(k): float(v) for k, v in thresholds.items()}
        self.forget_after = int(forget_after)
        self._sum: Dict[int, float] = {}
        self._count: Dict[int, int] = {}
        self._last: Dict[int, int] = {}
        self._latched: set = set()
        self.frame = 0

    def mean(self, track_id: int) -> Optional[float]:
        """The running mean score of a track, or None for an unknown id."""
        n = self._count.get(int(track_id))
        return self._sum[int(track_id)] / n if n else None

    def __call__(self, tracks: List) -> List:
        self.frame += 1
        published = []
        for t in tracks:
            tid = int(t.id)
            self._sum[tid] = self._sum.get(tid, 0.0) + float(t.score)
            self._count[tid] = self._count.get(tid, 0) + 1
            self._last[tid] = self.frame
            thr = self.thresholds.get(int(t.label))
            stat = float(t.score) if self.rule == "current" else self._sum[tid] / self._count[tid]
            if thr is None or stat >= thr or tid in self._latched:          # the evaluation's >=
                published.append(t)
                if self.rule == "latch":
                    self._latched.add(tid)
        for tid in [i for i, f in self._last.items() if self.frame - f > self.forget_after]:
            del self._sum[tid], self._count[tid], self._last[tid]
            self._latched.discard(tid)
        return published
