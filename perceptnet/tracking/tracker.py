"""AB3DMOT-style 3D multi-object tracker.

Per frame:
  0. **Ego-motion compensation** (optional): move every track into the current sensor
     frame with the ego transform since the previous frame, so the Kalman filters
     model motion relative to the world (AB3DMOT v2 does the same with KITTI's OXTS).
     Without it a static object seen from a moving car appears to move, and a track
     only one frame old (zero velocity) can lose it: a small object at 10 m/s ego
     speed shifts ~1 m per frame, past the 3D-IoU gate.
  1. **Predict** every active track forward with its constant-velocity Kalman filter.
  2. **Associate** detections to predicted tracks with the Hungarian algorithm on a
     3D-IoU cost matrix (gated by ``iou_threshold``).
  3. **Update** matched tracks; spawn new tracks for unmatched detections; age
     unmatched tracks and delete them once ``time_since_update`` exceeds ``max_age``.

:class:`TrackerConfig` holds the settings, one per class. Its defaults are the spec's tracker
(``configs/tracking.yaml``, profile ``spec``). Four options exist for tuning (plan A4), and
each is off by default:

* **coasting:** report a track for ``coast_frames`` frames after a miss, at its predicted box
  and with its score decayed by ``coast_decay`` per missed frame. AB3DMOT reports such tracks
  too; the spec's tracker reports only tracks updated in the current frame.
* **two-stage association** (``score_high``): detections scoring at least ``score_high`` are
  matched first; the rest can only extend tracks left unmatched and never start new ones.
* **Kalman noise** from the config (``p0``, ``q``, ``r``).
* **min_hits:** a track is reported only once it has this many hits.

Box format everywhere is the canonical ``[x, y, z, dx, dy, dz, heading]``.

Two implementations give the same tracks: ``Tracker(backend="reference")``, one Python object and
Kalman filter per track, and ``backend="batched"`` (:class:`BatchedTracker`, plan P5), which keeps
all tracks in arrays (:mod:`perceptnet.tracking.batched`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field, fields
from pathlib import Path
from typing import Dict, Iterator, List, Optional, Sequence

import numpy as np

from perceptnet.geometry.iou import iou_3d
from perceptnet.tracking.hungarian import associate
from perceptnet.tracking.kalman_filter_3d import KalmanFilter3D

BACKENDS = ("reference", "batched")
# The batched tracker reports the reference's tracks: identical KITTI tracking files and MOT
# summaries on the 10 tuning sequences (fused detections, both profiles, ego motion on and off)
# and the 11 validation sequences (oracle detections), and bitwise in tests/test_tracker.py. It is
# faster only with many objects: with 10 / 3 / 1 per class tracker it takes 0.60 ms per frame
# against the reference's 0.50 (20 / 5 / 2: 0.69 against 0.92), so the reference stays the default.
DEFAULT_BACKEND = "reference"


@dataclass
class TrackerConfig:
    """Settings of one class's tracker (see the module docstring); the defaults are the spec's."""

    iou_threshold: float = 0.1          # minimum 3D IoU of a detection-track match
    max_age: int = 3                    # delete a track once time_since_update exceeds this
    min_hits: int = 1                   # report a track once it has this many hits
    coast_frames: int = 0               # report unmatched tracks for this many frames (0 = never)
    coast_decay: float = 0.5            # score multiplier per missed frame while coasting
    score_high: Optional[float] = None  # two-stage association threshold (None = one stage)
    p0: Optional[Sequence[float]] = None   # initial state variance, 10 values (None = spec's)
    q: Optional[Sequence[float]] = None    # process noise variance, 10 values
    r: Optional[Sequence[float]] = None    # measurement noise variance, 7 values

    @classmethod
    def from_dict(cls, d: Optional[dict]) -> "TrackerConfig":
        known = {f.name for f in fields(cls)}
        unknown = set(d or {}) - known
        if unknown:
            raise KeyError(f"unknown tracker settings {sorted(unknown)}")
        return cls(**(d or {}))

    def to_dict(self) -> dict:
        return {k: (list(v) if isinstance(v, (tuple, np.ndarray)) else v) for k, v in asdict(self).items()}


def load_tracking_profile(path, profile: str, classes: Sequence[str]) -> Dict[str, TrackerConfig]:
    """``{class: TrackerConfig}`` of ``profile`` in a ``configs/tracking.yaml``-style file: its
    ``default`` settings, overridden per class."""
    import yaml

    profiles = yaml.safe_load(Path(path).read_text())["profiles"]
    if profile not in profiles:
        raise KeyError(f"no tracking profile {profile!r} in {path} (have {sorted(profiles)})")
    prof = profiles[profile] or {}
    base = prof.get("default") or {}
    return {c: TrackerConfig.from_dict({**base, **((prof.get("classes") or {}).get(c) or {})}) for c in classes}


def load_covariance_scale(path, profile: str, classes: Sequence[str]) -> Dict[str, tuple]:
    """``{class: (position, velocity)}`` from ``profile``'s ``covariance_scale`` map: the factors
    that make the published covariance match the errors measured on the tuning sequences
    (``scripts/speed_check.py``). The Kalman covariance itself serves association; these only
    scale what the node publishes. Classes the map leaves out get ``(1.0, 1.0)``."""
    import yaml

    profiles = yaml.safe_load(Path(path).read_text())["profiles"]
    if profile not in profiles:
        raise KeyError(f"no tracking profile {profile!r} in {path} (have {sorted(profiles)})")
    scale = (profiles[profile] or {}).get("covariance_scale") or {}
    unknown = set(scale) - set(classes)
    if unknown:
        raise ValueError(f"covariance_scale names unknown classes {sorted(unknown)}")
    return {c: (float(scale.get(c, {}).get("position", 1.0)), float(scale.get(c, {}).get("velocity", 1.0)))
            for c in classes}


def load_publish_thresholds(path, profile: str, classes: Sequence[str], key: str = "publish") -> Dict[str, object]:
    """``{class: threshold or rule}`` from ``profile``'s ``publish`` map (or ``key``'s, e.g.
    ``publish_camera_off``: the classes whose rule differs for scans without a camera image) in a
    ``configs/tracking.yaml``-style file: the running mean score a track needs before a live node
    publishes it, or a rule ``{start, keep, min_hits}``
    (:class:`perceptnet.tracking.publish.TrackPublisher`, checked by
    :func:`~perceptnet.tracking.publish.publish_rule`). Classes it leaves out, or a profile without
    the map, publish every reported track."""
    from perceptnet.tracking.publish import publish_rule

    import yaml

    profiles = yaml.safe_load(Path(path).read_text())["profiles"]
    if profile not in profiles:
        raise KeyError(f"no tracking profile {profile!r} in {path} (have {sorted(profiles)})")
    publish = (profiles[profile] or {}).get(key) or {}
    unknown = set(publish) - set(classes)
    if unknown:
        raise KeyError(f"publish thresholds for unknown classes {sorted(unknown)}")
    for c, v in publish.items():
        publish_rule(v)                                  # fails early on a malformed rule
    return {c: (dict(v) if isinstance(v, dict) else float(v)) for c, v in publish.items()}


def load_publish_rule(path, profile: str) -> str:
    """The profile's ``publish_rule`` (:class:`perceptnet.tracking.publish.TrackPublisher`'s ``rule``),
    ``mean`` when it names none."""
    import yaml

    return (yaml.safe_load(Path(path).read_text())["profiles"][profile] or {}).get("publish_rule") or "mean"


@dataclass
class TrackState:
    """A snapshot of one tracked object, returned to the caller each frame."""

    id: int
    box: np.ndarray            # (7,) [x, y, z, dx, dy, dz, heading]
    velocity: np.ndarray       # (3,) [vx, vy, vz] per frame
    score: float
    label: int
    age: int                   # frames since birth
    hits: int                  # number of detections associated so far
    time_since_update: int     # frames since the last associated detection
    covariance: Optional[np.ndarray] = field(default=None, repr=False, compare=False)
    # (6, 6) Kalman covariance of (x, y, z, vx, vy, vz): m and m per frame


# the state indices of position and velocity, in the order of TrackState.covariance
POS_VEL = np.array([0, 1, 2, 7, 8, 9])


@dataclass
class Track:
    """Internal per-object track wrapping a Kalman filter."""

    kf: KalmanFilter3D
    id: int
    label: int
    score: float
    age: int = 1
    hits: int = 1
    time_since_update: int = 0
    _last_prediction: Optional[np.ndarray] = field(default=None, repr=False)

    @classmethod
    def from_detection(cls, box: np.ndarray, score: float, label: int, track_id: int,
                       config: Optional[TrackerConfig] = None) -> "Track":
        kf = KalmanFilter3D(box)
        if config is not None:
            if config.p0 is not None:
                kf.P = np.diag(np.asarray(config.p0, dtype=np.float64))
            if config.q is not None:
                kf.Q = np.diag(np.asarray(config.q, dtype=np.float64))
            if config.r is not None:
                kf.R = np.diag(np.asarray(config.r, dtype=np.float64))
        return cls(kf=kf, id=track_id, label=int(label), score=float(score))

    def predict(self) -> np.ndarray:
        self._last_prediction = self.kf.predict()
        self.age += 1
        self.time_since_update += 1
        return self._last_prediction

    def update(self, box: np.ndarray, score: float, label: int) -> None:
        self.kf.update(box)
        self.hits += 1
        self.time_since_update = 0
        self.score = float(score)
        self.label = int(label)

    def to_state(self, score: Optional[float] = None) -> TrackState:
        return TrackState(
            id=self.id,
            box=self.kf.box,
            velocity=self.kf.velocity,
            score=self.score if score is None else float(score),
            label=self.label,
            age=self.age,
            hits=self.hits,
            time_since_update=self.time_since_update,
            covariance=self.kf.P[np.ix_(POS_VEL, POS_VEL)].copy(),
        )


class Tracker:
    """AB3DMOT tracker.

    Args:
        iou_threshold: minimum 3D IoU for a detection-track match.
        max_age: a track is deleted once ``time_since_update`` exceeds this.
        min_hits: a track is only *reported* once it has this many hits (it still
            exists and is matched before then). Set 0 to report immediately.
        id_source: optional iterator of track ids, shared by several trackers (one per
            class) so ids stay unique across them.
        config: a :class:`TrackerConfig`; when given it replaces the three settings above.
        backend: ``"reference"`` or ``"batched"`` (:class:`BatchedTracker`: the same tracks, with
            the per-frame work on arrays); default :data:`DEFAULT_BACKEND`.
    """

    def __new__(cls, *args, backend: Optional[str] = None, **kwargs):
        backend = backend or DEFAULT_BACKEND
        if backend not in BACKENDS:
            raise ValueError(f"tracker backend must be one of {BACKENDS}, got {backend!r}")
        return super().__new__(BatchedTracker if cls is Tracker and backend == "batched" else cls)

    def __init__(self, iou_threshold: float = 0.1, max_age: int = 3, min_hits: int = 1,
                 id_source: Optional[Iterator[int]] = None, config: Optional[TrackerConfig] = None,
                 backend: Optional[str] = None):
        self.config = config or TrackerConfig(iou_threshold=iou_threshold, max_age=max_age, min_hits=min_hits)
        self.iou_threshold = self.config.iou_threshold
        self.max_age = self.config.max_age
        self.min_hits = self.config.min_hits
        self._id_source = id_source          # e.g. one itertools.count() shared by per-class trackers
        self.reset()

    def reset(self) -> None:
        self.tracks: List[Track] = []
        self._next_id = 0
        self.frame_count = 0

    def _new_id(self) -> int:
        if self._id_source is not None:
            return int(next(self._id_source))
        tid = self._next_id
        self._next_id += 1
        return tid

    def update(
        self,
        boxes: np.ndarray,
        scores: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        ego_transform: Optional[np.ndarray] = None,
    ) -> List[TrackState]:
        """Advance the tracker one frame with the current detections.

        Args:
            boxes: ``(N, 7)`` canonical boxes (may be empty).
            scores: ``(N,)`` confidences (defaults to ones).
            labels: ``(N,)`` integer class ids (defaults to zeros).
            ego_transform: optional 4x4 transform from the previous frame's sensor
                coordinates to the current one's; tracks are moved by it first.

        Returns:
            Reported tracks for this frame (those with ``hits >= min_hits`` and a
            fresh update, plus recently-seen tracks during the warm-up window).
        """
        self.frame_count += 1
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        n = len(boxes)
        scores = np.ones(n) if scores is None else np.asarray(scores, dtype=np.float64).reshape(n)
        labels = np.zeros(n, dtype=int) if labels is None else np.asarray(labels).reshape(n).astype(int)

        # 0. ego-motion compensation, 1. predict
        if ego_transform is not None:
            for t in self.tracks:
                t.kf.transform(ego_transform)
        predicted = np.array([t.predict() for t in self.tracks]).reshape(-1, 7)

        # 2. associate: all detections at once, or high-score detections first and the rest
        # only to the tracks left over (they never start a track)
        cfg = self.config
        if n and len(self.tracks):
            iou = iou_3d(boxes, predicted)
        else:
            iou = np.zeros((n, len(self.tracks)))
        if cfg.score_high is None:
            matches, unmatched_det, _ = associate(iou, self.iou_threshold)
        else:
            high = np.nonzero(scores >= cfg.score_high)[0]
            low = np.nonzero(scores < cfg.score_high)[0]
            m1, u1, ut = associate(iou[high], self.iou_threshold)
            matches = [(int(high[d]), t) for d, t in m1]
            m2, _, _ = associate(iou[low][:, ut], self.iou_threshold)
            matches += [(int(low[d]), ut[t]) for d, t in m2]
            unmatched_det = [int(high[d]) for d in u1]

        # 3a. update matched
        for d, t in matches:
            self.tracks[t].update(boxes[d], scores[d], labels[d])

        # 3b. spawn tracks for unmatched detections
        for d in unmatched_det:
            self.tracks.append(
                Track.from_detection(boxes[d], scores[d], labels[d], self._new_id(), cfg)
            )

        # 3c. cull stale tracks
        self.tracks = [t for t in self.tracks if t.time_since_update <= self.max_age]

        # 4. report: tracks updated now, and with coasting those missed for up to coast_frames
        reported: List[TrackState] = []
        warming = self.frame_count <= self.min_hits
        for t in self.tracks:
            if not (t.hits >= self.min_hits or warming):
                continue
            if t.time_since_update == 0:
                reported.append(t.to_state())
            elif t.time_since_update <= cfg.coast_frames:
                reported.append(t.to_state(t.score * cfg.coast_decay ** t.time_since_update))
        return reported

    @property
    def active_ids(self) -> List[int]:
        return [t.id for t in self.tracks]


class BatchedTracker(Tracker):
    """:class:`Tracker` with each frame's work on arrays (plan P5): one Kalman bank for all tracks
    (:class:`~perceptnet.tracking.batched.KalmanBank`) and the IoU of all detection-track pairs at
    once (:func:`~perceptnet.tracking.batched.iou_3d_batched`). Every step, and the order of the
    tracks, is the reference's, so it reports the same tracks."""

    def reset(self) -> None:
        from perceptnet.tracking.batched import KalmanBank

        cfg = self.config
        self._bank = KalmanBank(p0=cfg.p0, q=cfg.q, r=cfg.r)
        self._ids = np.zeros(0, dtype=np.int64)
        self._labels = np.zeros(0, dtype=np.int64)
        self._scores = np.zeros(0)
        self._age = np.zeros(0, dtype=np.int64)
        self._hits = np.zeros(0, dtype=np.int64)
        self._tsu = np.zeros(0, dtype=np.int64)        # frames since the last update
        self._next_id = 0
        self.frame_count = 0

    @property
    def tracks(self) -> List[TrackState]:
        """Snapshots of the live tracks, in order (the reference holds Track objects)."""
        return [self._state(t) for t in range(len(self._ids))]

    @property
    def active_ids(self) -> List[int]:
        return [int(i) for i in self._ids]

    def _state(self, t: int, score: Optional[float] = None) -> TrackState:
        return TrackState(id=int(self._ids[t]), box=self._bank.x[t, :7].copy(), velocity=self._bank.x[t, 7:10].copy(),
                          score=float(self._scores[t]) if score is None else float(score), label=int(self._labels[t]),
                          age=int(self._age[t]), hits=int(self._hits[t]), time_since_update=int(self._tsu[t]),
                          covariance=self._bank.P[t][np.ix_(POS_VEL, POS_VEL)].copy())

    def update(
        self,
        boxes: np.ndarray,
        scores: Optional[np.ndarray] = None,
        labels: Optional[np.ndarray] = None,
        ego_transform: Optional[np.ndarray] = None,
    ) -> List[TrackState]:
        from perceptnet.tracking.batched import iou_3d_batched

        self.frame_count += 1
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        n = len(boxes)
        scores = np.ones(n) if scores is None else np.asarray(scores, dtype=np.float64).reshape(n)
        labels = np.zeros(n, dtype=int) if labels is None else np.asarray(labels).reshape(n).astype(int)

        # 0. ego-motion compensation, 1. predict
        if ego_transform is not None:
            self._bank.transform(ego_transform)
        predicted = self._bank.predict()
        self._age += 1
        self._tsu += 1

        # 2. associate, as the reference does
        cfg = self.config
        iou = iou_3d_batched(boxes, predicted) if n and len(predicted) else np.zeros((n, len(predicted)))
        if cfg.score_high is None:
            matches, unmatched_det, _ = associate(iou, self.iou_threshold)
        else:
            high = np.nonzero(scores >= cfg.score_high)[0]
            low = np.nonzero(scores < cfg.score_high)[0]
            m1, u1, ut = associate(iou[high], self.iou_threshold)
            matches = [(int(high[d]), t) for d, t in m1]
            m2, _, _ = associate(iou[low][:, ut], self.iou_threshold)
            matches += [(int(low[d]), ut[t]) for d, t in m2]
            unmatched_det = [int(high[d]) for d in u1]

        # 3a. update matched
        if matches:
            det = np.array([d for d, _ in matches], dtype=np.intp)
            trk = np.array([t for _, t in matches], dtype=np.intp)
            self._bank.update(trk, boxes[det])
            self._hits[trk] += 1
            self._tsu[trk] = 0
            self._scores[trk] = scores[det]
            self._labels[trk] = labels[det]

        # 3b. spawn tracks for unmatched detections, in order
        if unmatched_det:
            new = np.array(unmatched_det, dtype=np.intp)
            self._bank.add(boxes[new])
            self._ids = np.concatenate([self._ids, [self._new_id() for _ in unmatched_det]]).astype(np.int64)
            self._labels = np.concatenate([self._labels, labels[new]]).astype(np.int64)
            self._scores = np.concatenate([self._scores, scores[new]])
            ones = np.ones(len(new), dtype=np.int64)
            self._age = np.concatenate([self._age, ones])
            self._hits = np.concatenate([self._hits, ones])
            self._tsu = np.concatenate([self._tsu, np.zeros(len(new), dtype=np.int64)])

        # 3c. cull stale tracks
        keep = self._tsu <= self.max_age
        if not keep.all():
            self._bank.keep(keep)
            self._ids, self._labels, self._scores = self._ids[keep], self._labels[keep], self._scores[keep]
            self._age, self._hits, self._tsu = self._age[keep], self._hits[keep], self._tsu[keep]

        # 4. report
        reported: List[TrackState] = []
        warming = self.frame_count <= self.min_hits
        for t in range(len(self._ids)):
            if not (self._hits[t] >= self.min_hits or warming):
                continue
            since = int(self._tsu[t])
            if since == 0:
                reported.append(self._state(t))
            elif since <= cfg.coast_frames:
                reported.append(self._state(t, float(self._scores[t]) * cfg.coast_decay ** since))
        return reported


def count_id_switches(gt_id_per_frame: List[Dict[int, int]]) -> int:
    """Count ID switches given, per frame, a mapping ``{gt_object: assigned_track_id}``.

    A switch is counted when a ground-truth object's assigned track id changes
    between consecutive frames in which it appears. Useful for the tracking
    evaluation and tests.
    """
    switches = 0
    last_assignment: Dict[int, int] = {}
    for frame in gt_id_per_frame:
        for gt_obj, trk_id in frame.items():
            if gt_obj in last_assignment and last_assignment[gt_obj] != trk_id:
                switches += 1
            last_assignment[gt_obj] = trk_id
    return switches
