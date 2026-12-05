"""Laser rings of KITTI's Velodyne HDL-64E scans, and thinning them to fewer beams (plan A5).

nuScenes' LiDAR has 32 beams to KITTI's 64. Training on KITTI scans thinned like a sparser
sensor is meant to help the KITTI-trained models transfer (``augmentation.beam_sim``).

**Rings from scan order.** A KITTI scan stores its points laser by laser, from the top laser
down. Each laser's points follow azimuth through one full turn that starts facing forward:
azimuth 0, where KITTI triggers the camera. Along the scan, the unwrapped azimuth therefore
grows by one full turn per laser, and a point's ring is the number of turns it lies past the
start (:func:`scan_rings`). The start must be the fixed forward direction, not the first
point. The top laser often sees only sky for its first few degrees, and counting from its
first return moved a 4–6° slice of every other ring into the ring above.

On KITTI tracking scans this gives 64 rings with strictly decreasing elevations. The
elevation spread within a ring, measured on points beyond 20 m, has a median of 0.09–0.13°;
nearer points differ more because the lasers sit at different heights on the sensor. The
scan order exists only in the full scan, so rings are computed before the camera-view crop
and carried along with the points. Clouds without that order (shuffled points, synthetic
fixtures) fall back to binning by elevation angle against the sensor's nominal layout
(:func:`elevation_rings`).
"""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

# HDL-64E S2 nominal layout: upper block 32 lasers +2.0 .. -8.33 deg (~1/3 deg apart), lower block
# 32 lasers -8.83 .. -24.33 deg (~1/2 deg apart), ring 0 the highest
HDL64_ELEVATIONS_DEG = np.r_[np.linspace(2.0, -8.33, 32), np.linspace(-8.83, -24.33, 32)]
BEAM_SIM_MODES = ("rings_1_of_2", "rings_1_of_2_points_1_of_2", "rings_1_of_3")


def elevation_deg(points: np.ndarray) -> np.ndarray:
    p = np.asarray(points)
    return np.degrees(np.arctan2(p[:, 2], np.hypot(p[:, 0], p[:, 1])))


def scan_rings(points: np.ndarray, start_deg: float = 0.0,
               expected: Sequence[int] = (60, 66)) -> Optional[np.ndarray]:
    """Ring index (0 = top laser) of every point of a full scan in its stored order, or None
    if the order does not look like a scan (azimuth not increasing, wrong ring count, or ring
    elevations that do not fall from one ring to the next). ``start_deg``: azimuth where each
    laser's turn begins (KITTI: 0, forward)."""
    p = np.asarray(points)
    if len(p) < 1000:
        return None
    turns = np.unwrap(np.arctan2(p[:, 1], p[:, 0]))
    step = float(np.median(np.diff(turns)))
    if step <= 0:
        return None
    # the start of the first turn: the forward direction at or before the first point
    lead = (turns[0] - np.radians(start_deg) + np.pi) % (2 * np.pi) - np.pi
    ref = turns[0] - max(lead, 0.0)
    rings = np.floor((turns - ref + step / 2) / (2 * np.pi)).astype(np.int64)
    n = int(rings.max()) + 1
    if not (expected[0] <= n <= expected[1]) or rings.min() < 0:
        return None
    elev = elevation_deg(p)
    counts = np.bincount(rings, minlength=n)
    medians = np.array([np.median(elev[rings == k]) if counts[k] else np.nan for k in range(n)])
    ok = np.isfinite(medians)
    if (np.diff(medians[ok]) >= 0).mean() > 0.05:      # a scan's rings go top-down
        return None
    return rings


def elevation_rings(points: np.ndarray, elevations_deg: np.ndarray = HDL64_ELEVATIONS_DEG) -> np.ndarray:
    """Ring of each point by nearest laser elevation (fallback without scan order)."""
    elev = elevation_deg(points)
    e = np.asarray(elevations_deg)
    order = np.argsort(e)                                          # ascending for searchsorted
    es = e[order]
    i = np.clip(np.searchsorted(es, elev), 1, len(es) - 1)
    nearer = np.where(np.abs(elev - es[i - 1]) <= np.abs(elev - es[i]), i - 1, i)
    return order[nearer].astype(np.int64)


def point_rings(points: np.ndarray) -> np.ndarray:
    """:func:`scan_rings` when the cloud is a full scan in its stored order, else :func:`elevation_rings`."""
    rings = scan_rings(points)
    return rings if rings is not None else elevation_rings(points)


def beam_sim_keep(rings: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Mask of the points a sparser sensor would keep.

    * ``rings_1_of_2``: every second ring (32 of 64 beams), from a random first ring;
    * ``rings_1_of_2_points_1_of_2``: the same, and every second point along each kept ring,
      for roughly the horizontal resolution of a 32-beam sensor spinning at 20 Hz;
    * ``rings_1_of_3``: every third ring (about 21 beams, 1.25° apart in the upper block).
    """
    rings = np.asarray(rings, dtype=np.int64)
    if mode not in BEAM_SIM_MODES:
        raise ValueError(f"beam_sim mode must be one of {BEAM_SIM_MODES}, got {mode!r}")
    step = 3 if mode == "rings_1_of_3" else 2
    keep = (rings + int(rng.integers(step))) % step == 0
    if mode == "rings_1_of_2_points_1_of_2":
        idx = np.nonzero(keep)[0]
        # every second point within each ring, in the cloud's order (azimuth order for a scan)
        order = idx[np.argsort(rings[idx], kind="stable")]
        rank = np.arange(len(order)) - np.searchsorted(rings[order], rings[order], side="left")
        phase = int(rng.integers(2))
        keep[order[(rank + phase) % 2 == 1]] = False
    return keep
