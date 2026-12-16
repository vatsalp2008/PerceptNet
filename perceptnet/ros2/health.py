"""The perception node's health, without ROS: input ages, latency, skipped scans, mode, memory.

:class:`HealthMonitor` is fed by the node (each message's arrival, each processed scan, GPU memory)
and turns that into statuses in the shape of ``diagnostic_msgs/DiagnosticStatus`` (name, level,
message, key-values), which the node publishes on ``/diagnostics`` once a second. Levels follow
that message: 0 OK, 1 WARN, 2 ERROR.

It also decides the node's working mode from what is arriving:

* ``fusion``: scans paired with camera images;
* ``lidar_only``: scans without images (the camera is stale, or ``modality`` is ``lidar_only``);
  the fusion head zero-fills its image features (ADR-006), so detection carries on;
* ``camera_only``: the camera without scans (``modality`` ``camera_only``, or in ``fusion`` once
  the LiDAR has been silent for ``lidar_fallback_s``): the monocular fallback (``mono3d``) keeps
  objects and coarse positions, not accurate boxes;
* ``none``: neither sensor is arriving.
"""

from __future__ import annotations

import collections
import time
from dataclasses import dataclass, field
from typing import Callable, Dict, List, Optional

import numpy as np

OK, WARN, ERROR = 0, 1, 2


@dataclass
class Status:
    name: str
    level: int
    message: str
    values: Dict[str, str] = field(default_factory=dict)


class HealthMonitor:
    """Args:
        modality: the node's configured ``fusion``, ``lidar_only`` or ``camera_only``.
        odometry: whether ego-motion odometry is expected.
        budget_ms: per-scan time a scan must stay within (the sensor period, 100 ms at 10 Hz).
        stale_warn_s / stale_error_s: an input older than these is WARN / ERROR.
        camera_fallback: in ``fusion``, whether camera images drive detection once the LiDAR is silent.
        lidar_fallback_s: how long that silence is (default: when the LiDAR counts as stale).
        window: scans in the latency and skip statistics.
        startup_s: grace before a stream that has never arrived counts as an error.
        clock: seconds, monotonic (injected for tests).
    """

    def __init__(self, modality: str = "fusion", odometry: bool = False, budget_ms: float = 100.0,
                 stale_warn_s: float = 0.3, stale_error_s: float = 1.0, camera_fallback: bool = True,
                 lidar_fallback_s: float = 0.3,
                 window: int = 100, startup_s: float = 5.0, clock: Callable[[], float] = time.monotonic):
        self.modality, self.odometry = modality, bool(odometry)
        self.budget_ms, self.warn_s, self.error_s = float(budget_ms), float(stale_warn_s), float(stale_error_s)
        self.camera_fallback = bool(camera_fallback)
        self.lidar_fallback_s, self.startup_s, self.clock = float(lidar_fallback_s), float(startup_s), clock
        self.started = clock()
        self._last: Dict[str, float] = {}
        self._ms = collections.deque(maxlen=int(window))
        self._skipped = collections.deque(maxlen=int(window))   # skipped-scan count before each processed scan
        self._paired = collections.deque(maxlen=int(window))    # did the scan have its camera image
        self._last_skipped_total = 0
        self.tracks = 0
        self.tracking_resets = 0
        self.gpu_used = self.gpu_total = None

    # ------------------------------------------------------------------ #
    def message(self, stream: str) -> None:
        """A message arrived on ``lidar``, ``camera`` or ``odometry``."""
        self._last[stream] = self.clock()

    def scan(self, ms: float, skipped_total: int, paired: Optional[bool], tracks: int, resets: int) -> None:
        """One processed scan (or image, in camera-only): its time, the node's running count of
        skipped scans, whether a camera image was fused with it (None: no camera expected)."""
        self._ms.append(float(ms))
        self._skipped.append(max(0, int(skipped_total) - self._last_skipped_total))
        self._last_skipped_total = int(skipped_total)
        if paired is not None:
            self._paired.append(bool(paired))
        self.tracks, self.tracking_resets = int(tracks), int(resets)

    def gpu(self, used_bytes: int, total_bytes: int) -> None:
        self.gpu_used, self.gpu_total = int(used_bytes), int(total_bytes)

    def age(self, stream: str) -> Optional[float]:
        t = self._last.get(stream)
        return None if t is None else self.clock() - t

    # ------------------------------------------------------------------ #
    def lidar_stale(self) -> bool:
        """In ``fusion``: no scan for ``lidar_fallback_s`` while camera images keep arriving (the
        node then detects from the camera alone)."""
        if self.modality != "fusion" or not self.camera_fallback:
            return False
        lidar, camera = self.age("lidar"), self.age("camera")
        fresh_camera = camera is not None and camera < self.warn_s
        silent = (lidar is None and self.clock() - self.started > self.lidar_fallback_s) or \
                 (lidar is not None and lidar >= self.lidar_fallback_s)
        return fresh_camera and silent

    def mode(self) -> str:
        fresh = lambda s: (a := self.age(s)) is not None and a < self.warn_s  # noqa: E731
        if self.modality == "camera_only":
            return "camera_only" if fresh("camera") else "none"
        if self.lidar_stale():
            return "camera_only"
        if not fresh("lidar"):
            return "none"
        if self.modality == "lidar_only":
            return "lidar_only"
        recent = list(self._paired)[-10:]
        return "fusion" if fresh("camera") and (not recent or any(recent)) else "lidar_only"

    def _stream(self, name: str, what: str, needed: bool, stale_meaning: str) -> Status:
        a = self.age(name)
        if a is None:
            waited = self.clock() - self.started
            level = ERROR if needed and waited > self.startup_s else WARN
            return Status(f"perceptnet: {what}", level, f"no {what} messages yet ({waited:.1f} s)", {"age_s": "never"})
        level = OK if a < self.warn_s else (WARN if a < self.error_s or not needed else ERROR)
        msg = "ok" if level == OK else f"last message {a:.1f} s ago: {stale_meaning}"
        return Status(f"perceptnet: {what}", level, msg, {"age_s": f"{a:.3f}"})

    def statuses(self) -> List[Status]:
        out = []
        uses_lidar, uses_camera = self.modality != "camera_only", self.modality != "lidar_only"
        if uses_lidar:
            meaning = ("detecting from the camera alone" if self.modality == "fusion" and self.lidar_stale()
                       else "no detections")
            out.append(self._stream("lidar", "lidar", needed=self.modality == "lidar_only" or not self.lidar_stale(),
                                    stale_meaning=meaning))
        if uses_camera:
            out.append(self._stream("camera", "camera", needed=self.modality == "camera_only",
                                    stale_meaning="detecting from the LiDAR alone" if uses_lidar else "no detections"))
        if self.odometry:
            out.append(self._stream("odometry", "odometry", needed=False,
                                    stale_meaning="tracks are not ego-motion compensated"))
        out.append(self._processing())
        mode = self.mode()
        degraded = mode != self.modality
        level = ERROR if mode == "none" else (WARN if degraded else OK)
        text = {"fusion": "camera + LiDAR", "lidar_only": "LiDAR only", "camera_only": "camera only (monocular fallback)",
                "none": "no sensor input"}[mode]
        vals = {"mode": mode, "configured": self.modality, "tracks": str(self.tracks),
                "tracking_resets": str(self.tracking_resets)}
        if self._paired:
            vals["scans_with_image"] = f"{np.mean(self._paired):.2f}"
        out.append(Status("perceptnet: mode", level, text + (f" (configured: {self.modality})" if degraded else ""), vals))
        if self.gpu_total:
            share = self.gpu_used / self.gpu_total
            out.append(Status("perceptnet: gpu memory", WARN if share > 0.9 else OK, f"{100 * share:.0f}% in use",
                              {"used_mb": f"{self.gpu_used / 2**20:.0f}", "total_mb": f"{self.gpu_total / 2**20:.0f}"}))
        return out

    def _processing(self) -> Status:
        if not self._ms:
            return Status("perceptnet: processing", OK, "no scans processed yet", {})
        ms = np.asarray(self._ms)
        p50, p99 = np.percentile(ms, 50), np.percentile(ms, 99)
        skipped = int(np.sum(self._skipped))
        share = skipped / (skipped + len(ms))
        level = OK
        notes = []
        if p99 > self.budget_ms:
            level = ERROR
            notes.append(f"p99 {p99:.0f} ms over the {self.budget_ms:.0f} ms budget")
        elif p99 > 0.8 * self.budget_ms:
            level = WARN
            notes.append(f"p99 {p99:.0f} ms near the {self.budget_ms:.0f} ms budget")
        if share >= 0.5:
            level = ERROR
            notes.append(f"{100 * share:.0f}% of scans skipped")
        elif share >= 0.05:
            level = max(level, WARN)
            notes.append(f"{100 * share:.0f}% of scans skipped")
        msg = "; ".join(notes) or f"{p50:.0f} ms median, {p99:.0f} ms p99"
        return Status("perceptnet: processing", level, msg,
                      {"median_ms": f"{p50:.1f}", "p99_ms": f"{p99:.1f}", "budget_ms": f"{self.budget_ms:.0f}",
                       "skipped_share": f"{share:.3f}", "window": str(len(ms))})


class ChangeLog:
    """Which statuses to log: a level change once it has held for ``hold`` consecutive checks, so
    a status flickering at a threshold (an input arriving late on a loaded host) does not flood the
    log. ``/diagnostics`` itself always carries the current level."""

    def __init__(self, hold: int = 2):
        self.hold = int(hold)
        self.logged: Dict[str, int] = {}
        self._pending: Dict[str, tuple] = {}

    def changes(self, statuses: List[Status]) -> List[Status]:
        out = []
        for st in statuses:
            if st.level == self.logged.get(st.name, OK):
                self._pending.pop(st.name, None)
                continue
            level, n = self._pending.get(st.name, (None, 0))
            n = n + 1 if level == st.level else 1
            if n >= self.hold:
                out.append(st)
                self.logged[st.name] = st.level
                self._pending.pop(st.name, None)
            else:
                self._pending[st.name] = (st.level, n)
        return out
