"""Which tracks a live node publishes: AB3DMOT's track-score threshold, applied as tracks run.

AB3DMOT's MOTA (``perceptnet/evaluation/kitti_mot.py``) scores a track by the mean of its scores
over every frame it was reported in, coasted frames included, and keeps only tracks whose mean
reaches a per-class threshold; the evaluation picks that threshold afterwards, on the whole set.
A live node cannot look ahead, so :class:`TrackPublisher` keeps each track's mean over the frames
so far and decides in every frame whether to publish the track. The rules are chosen on the
tuning sequences (``scripts/choose_publish_thresholds.py``), never on val, and live in
``configs/tracking.yaml`` (:func:`perceptnet.tracking.tracker.load_publish_thresholds`).
"""

from __future__ import annotations

from typing import Dict, List, Optional, Union

PublishSpec = Union[float, Dict[str, float]]


def publish_rule(spec: PublishSpec, rule: str = "mean") -> Dict[str, float]:
    """``{start, keep, min_hits}`` for one class from its ``publish`` entry.

    A number is a threshold for the profile's ``rule``: ``start = keep = threshold`` (``mean`` and
    ``current``), or ``keep = -inf`` (``latch``). A mapping gives ``start`` and optionally ``keep``
    (default ``start``) and ``min_hits`` (default 1). (Not ``on`` / ``off``: YAML reads those as
    booleans.)
    """
    if isinstance(spec, dict):
        unknown = {str(k) for k in spec} - {"start", "keep", "min_hits"}
        if unknown or "start" not in spec:
            raise KeyError(f"a publish rule needs 'start' and may have 'keep', 'min_hits'; got {sorted(map(str, spec))}")
        start = float(spec["start"])
        keep = float(spec.get("keep", start))
        if keep > start:
            raise ValueError(f"publish rule keep ({keep}) must not exceed start ({start})")
        return {"start": start, "keep": keep, "min_hits": int(spec.get("min_hits", 1))}
    start = float(spec)
    return {"start": start, "keep": float("-inf") if rule == "latch" else start, "min_hits": 1}


class TrackPublisher:
    """Filter each frame's reported tracks (:class:`~perceptnet.tracking.tracker.TrackState`, any
    object with ``id``, ``label``, ``score`` and, for ``min_hits`` above 1, ``hits``).

    Each class has a rule ``{start, keep, min_hits}`` (:func:`publish_rule`). A track that is not
    published starts being published once its statistic reaches ``start`` and it has at least
    ``min_hits`` associated detections; a published track stays published while its statistic
    reaches ``keep`` (``keep <= start``: hysteresis). ``keep = start`` and ``min_hits = 1`` is a
    plain threshold on every frame.

    Args:
        thresholds: per label (class index) a threshold or a rule mapping; labels without one are
            always published.
        forget_after: frames a track id may go unreported before its state is dropped (longer
            than any track survives a miss: ``max_age`` plus coasting).
        rule: the statistic and how a bare threshold reads. ``"mean"``: the track's mean score so
            far (AB3DMOT's statistic, causal). ``"current"``: its score in this frame. ``"latch"``:
            the mean so far, and a track that reached its threshold once stays published, as
            AB3DMOT keeps a qualifying track whole.
        camera_off: per label, the threshold or rule for frames without a camera image (called
            with ``camera=False``); labels it leaves out keep their ``thresholds`` entry. The fusion
            head re-scores pedestrians with the image, so without it far more weak LiDAR candidates
            reach the tracker.
    """

    RULES = ("mean", "current", "latch")

    def __init__(self, thresholds: Dict[int, PublishSpec], forget_after: int = 10, rule: str = "mean",
                 camera_off: Optional[Dict[int, PublishSpec]] = None):
        if rule not in self.RULES:
            raise ValueError(f"rule must be one of {self.RULES}, got {rule!r}")
        self.rule = rule
        self.rules = {int(k): publish_rule(v, rule) for k, v in thresholds.items()}
        self.camera_off_rules = {int(k): publish_rule(v, rule) for k, v in (camera_off or {}).items()}
        self.forget_after = int(forget_after)
        self._sum: Dict[int, float] = {}
        self._count: Dict[int, int] = {}
        self._last: Dict[int, int] = {}
        self._on: set = set()
        self.frame = 0

    def reset(self) -> None:
        """Forget every track (tracking restarted)."""
        self._sum.clear(), self._count.clear(), self._last.clear(), self._on.clear()
        self.frame = 0

    @property
    def thresholds(self) -> Dict[int, float]:
        """Per label the score a track needs to start being published (``start``)."""
        return {k: r["start"] for k, r in self.rules.items()}

    def mean(self, track_id: int) -> Optional[float]:
        """The running mean score of a track, or None for an unknown id."""
        n = self._count.get(int(track_id))
        return self._sum[int(track_id)] / n if n else None

    def __call__(self, tracks: List, camera: bool = True) -> List:
        """The tracks to publish this frame; ``camera``: whether the frame had its camera image."""
        self.frame += 1
        published = []
        for t in tracks:
            tid = int(t.id)
            self._sum[tid] = self._sum.get(tid, 0.0) + float(t.score)
            self._count[tid] = self._count.get(tid, 0) + 1
            self._last[tid] = self.frame
            r = self.rules.get(int(t.label))
            if not camera:
                r = self.camera_off_rules.get(int(t.label), r)
            if r is None:
                published.append(t)
                continue
            stat = float(t.score) if self.rule == "current" else self._sum[tid] / self._count[tid]
            if tid in self._on:
                keep = stat >= r["keep"]                         # the evaluation's >=
            else:
                keep = stat >= r["start"] and (r["min_hits"] <= 1 or int(t.hits) >= r["min_hits"])
            if keep:
                self._on.add(tid)
                published.append(t)
            else:
                self._on.discard(tid)
        for tid in [i for i, f in self._last.items() if self.frame - f > self.forget_after]:
            del self._sum[tid], self._count[tid], self._last[tid]
            self._on.discard(tid)
        return published
