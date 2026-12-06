"""The tracker's per-frame work on arrays (plan P5): the 3D IoU of all detection-track pairs, and the
Kalman filters of all tracks, so a frame costs a few NumPy calls instead of a Python loop per pair
and per track.

* :func:`iou_3d_batched` is :func:`perceptnet.geometry.iou.iou_3d` with the exact polygon clipping
  run for all candidate pairs at once, step for step as ``convex_intersection_area`` does it. The
  reference takes its dot products from BLAS, whose rounding depends on the library (fused
  multiply-adds, summation order); these are spelled out, so the two can differ in the last bit of
  an IoU, which only matters for a pair exactly at the association threshold.
* :class:`KalmanBank` holds the states and covariances of all of one tracker's tracks and applies
  :class:`~perceptnet.tracking.kalman_filter_3d.KalmanFilter3D`'s steps to all (or the matched)
  tracks at once. Stacked ``matmul`` and ``inv`` run the same BLAS and LAPACK routine on each
  track's matrices as the per-track filter does, so the results are identical.
"""

from __future__ import annotations

from typing import Optional

import numpy as np

from perceptnet.geometry.boxes import box_volume, boxes_to_bev_corners
from perceptnet.geometry.heading import normalize_angle
from perceptnet.tracking.kalman_filter_3d import ANGLE_IDX

_MAX_VERTS = 8


def _take(arr: np.ndarray, idx: np.ndarray) -> np.ndarray:
    """``arr[p, idx[p, k]]`` for ``(P, V, ...)`` ``arr`` and ``(P, K)`` ``idx``."""
    return arr[np.arange(len(arr))[:, None], idx]


def clip_areas(subject: np.ndarray, clip: np.ndarray) -> np.ndarray:
    """Areas of ``subject[p] ∩ clip[p]`` for ``(P, 4, 2)`` convex quadrilaterals, with the steps of
    ``convex_intersection_area``: the clip polygon made counter-clockwise; Sutherland-Hodgman against
    each of its edges, every input vertex emitting the edge crossing (if its side changed since the
    previous vertex) and then itself (if inside); the shoelace area of what is left."""
    P = len(subject)
    if P == 0:
        return np.zeros(0)
    x, y = clip[..., 0], clip[..., 1]
    xr, yr = np.roll(x, -1, axis=1), np.roll(y, -1, axis=1)
    signed = 0.5 * ((x[:, 0] * yr[:, 0] + x[:, 1] * yr[:, 1] + x[:, 2] * yr[:, 2] + x[:, 3] * yr[:, 3])
                    - (y[:, 0] * xr[:, 0] + y[:, 1] * xr[:, 1] + y[:, 2] * xr[:, 2] + y[:, 3] * xr[:, 3]))
    clip = np.where((signed >= 0)[:, None, None], clip, clip[:, ::-1])
    pts = np.zeros((P, _MAX_VERTS, 2))
    pts[:, :4] = subject
    n = np.full(P, 4)
    slots = np.arange(_MAX_VERTS)
    for i in range(4):
        a, b = clip[:, i], clip[:, (i + 1) % 4]
        edge = b - a
        nx, ny = -edge[:, 1:2], edge[:, 0:1]                       # inward normal, (P, 1) each
        inside = nx * (pts[..., 0] - a[:, 0:1]) + ny * (pts[..., 1] - a[:, 1:2]) >= 0
        valid = slots[None, :] < n[:, None]
        prev_idx = (slots[None, :] - 1) % np.maximum(n, 1)[:, None]
        prev = _take(pts, prev_idx)
        prev_inside = _take(inside, prev_idx)
        # _line_intersect(prev, cur, a, b): the crossing of prev -> cur with the edge's line
        d1 = pts - prev
        denom = d1[..., 0] * edge[:, 1:2] - d1[..., 1] * edge[:, 0:1]
        degenerate = np.abs(denom) < 1e-12
        with np.errstate(divide="ignore", invalid="ignore"):        # degenerate slots are replaced below
            t = ((a[:, 0:1] - prev[..., 0]) * edge[:, 1:2] - (a[:, 1:2] - prev[..., 1]) * edge[:, 0:1]) / denom
            crossing = np.where(degenerate[..., None], pts, prev + t[..., None] * d1)
        # per input vertex, in order: its crossing, then itself; the emitted ones packed to the front
        candidates = np.empty((P, 2 * _MAX_VERTS, 2))
        candidates[:, 0::2], candidates[:, 1::2] = crossing, pts
        emit = np.empty((P, 2 * _MAX_VERTS), dtype=bool)
        emit[:, 0::2], emit[:, 1::2] = valid & (inside != prev_inside), valid & inside
        rows, cols = np.nonzero(emit)
        pts = np.zeros((P, _MAX_VERTS, 2))
        pts[rows, (np.cumsum(emit, axis=1) - 1)[rows, cols]] = candidates[rows, cols]
        n = emit.sum(axis=1)
    # shoelace: 0.5 |sum x_k y_k+1 - sum y_k x_k+1|, summed in vertex order
    nxt = _take(pts, (slots[None, :] + 1) % np.maximum(n, 1)[:, None])
    valid = slots[None, :] < n[:, None]
    xy = np.where(valid, pts[..., 0] * nxt[..., 1], 0.0)
    yx = np.where(valid, pts[..., 1] * nxt[..., 0], 0.0)
    sum_xy, sum_yx = np.zeros(P), np.zeros(P)
    for k in range(_MAX_VERTS):
        sum_xy = sum_xy + xy[:, k]
        sum_yx = sum_yx + yx[:, k]
    return np.where(n >= 3, 0.5 * np.abs(sum_xy - sum_yx), 0.0)


def iou_3d_batched(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Pairwise 3D IoU of ``(N, 7)`` and ``(M, 7)`` boxes, as :func:`perceptnet.geometry.iou.iou_3d`:
    rotated BEV intersection (clipped only where the axis-aligned bounds overlap) times the
    vertical overlap, over the union of the volumes."""
    a = np.atleast_2d(np.asarray(boxes_a, dtype=np.float64))
    b = np.atleast_2d(np.asarray(boxes_b, dtype=np.float64))
    n, m = len(a), len(b)
    inter_area = np.zeros((n, m))
    if n and m:
        a_corners = boxes_to_bev_corners(a).reshape(-1, 4, 2)
        b_corners = boxes_to_bev_corners(b).reshape(-1, 4, 2)
        a_min, a_max = a_corners.min(axis=1), a_corners.max(axis=1)
        b_min, b_max = b_corners.min(axis=1), b_corners.max(axis=1)
        overlap = ((a_min[:, None, 0] <= b_max[None, :, 0]) & (b_min[None, :, 0] <= a_max[:, None, 0])
                   & (a_min[:, None, 1] <= b_max[None, :, 1]) & (b_min[None, :, 1] <= a_max[:, None, 1]))
        ii, jj = np.nonzero(overlap)
        inter_area[ii, jj] = clip_areas(a_corners[ii], b_corners[jj])
    a_zmin = (a[:, 2] - a[:, 5] / 2.0)[:, None]
    a_zmax = (a[:, 2] + a[:, 5] / 2.0)[:, None]
    b_zmin = (b[:, 2] - b[:, 5] / 2.0)[None, :]
    b_zmax = (b[:, 2] + b[:, 5] / 2.0)[None, :]
    overlap_h = np.clip(np.minimum(a_zmax, b_zmax) - np.maximum(a_zmin, b_zmin), 0, None)
    inter_vol = inter_area * overlap_h
    union = box_volume(a)[:, None] + box_volume(b)[None, :] - inter_vol
    return np.where(union > 0, inter_vol / union, 0.0)


class KalmanBank:
    """The constant-velocity Kalman filters of all of one tracker's tracks, as arrays: states
    ``x`` ``(T, 10)`` and covariances ``P`` ``(T, 10, 10)``, row t being track t.

    ``p0``, ``q``, ``r``: diagonals replacing the default initial covariance, process noise and
    measurement noise (as :class:`~perceptnet.tracking.tracker.TrackerConfig` gives them).
    """

    def __init__(self, dt: float = 1.0, p0=None, q=None, r=None):
        self.F = np.eye(10)
        self.F[0, 7] = self.F[1, 8] = self.F[2, 9] = dt
        self.H = np.zeros((7, 10))
        self.H[:7, :7] = np.eye(7)
        self.P0 = np.eye(10) * 10.0
        self.P0[7:, 7:] *= 1000.0
        self.Q = np.eye(10)
        self.Q[7:, 7:] *= 0.01
        self.R = np.eye(7)
        if p0 is not None:
            self.P0 = np.diag(np.asarray(p0, dtype=np.float64))
        if q is not None:
            self.Q = np.diag(np.asarray(q, dtype=np.float64))
        if r is not None:
            self.R = np.diag(np.asarray(r, dtype=np.float64))
        self.x = np.zeros((0, 10))
        self.P = np.zeros((0, 10, 10))

    def __len__(self) -> int:
        return len(self.x)

    def add(self, boxes: np.ndarray) -> None:
        """Start a filter for each ``(K, 7)`` box, appended in order."""
        boxes = np.asarray(boxes, dtype=np.float64).reshape(-1, 7)
        x = np.zeros((len(boxes), 10))
        x[:, :7] = boxes
        self.x = np.concatenate([self.x, x])
        self.P = np.concatenate([self.P, np.broadcast_to(self.P0, (len(boxes), 10, 10))])

    def keep(self, mask: np.ndarray) -> None:
        self.x, self.P = self.x[mask], self.P[mask]

    def transform(self, T: np.ndarray) -> None:
        """Re-express every state in another frame (ego-motion compensation), as
        ``KalmanFilter3D.transform``."""
        if not len(self):
            return
        T = np.asarray(T, dtype=np.float64)
        R, t = T[:3, :3], T[:3, 3]
        self.x[:, 0:3] = np.matmul(R, np.ascontiguousarray(self.x[:, 0:3])[..., None])[..., 0] + t
        self.x[:, 7:10] = np.matmul(R, np.ascontiguousarray(self.x[:, 7:10])[..., None])[..., 0]
        self.x[:, ANGLE_IDX] = normalize_angle(self.x[:, ANGLE_IDX] + np.arctan2(R[1, 0], R[0, 0]))
        J = np.eye(10)
        J[0:3, 0:3] = R
        J[7:10, 7:10] = R
        self.P = np.matmul(np.matmul(J, self.P), J.T)

    def predict(self) -> np.ndarray:
        """Advance every state one step; returns the predicted boxes ``(T, 7)``."""
        if not len(self):
            return np.zeros((0, 7))
        self.x = np.matmul(self.F, self.x[..., None])[..., 0]
        self.x[:, ANGLE_IDX] = normalize_angle(self.x[:, ANGLE_IDX])
        self.P = np.matmul(np.matmul(self.F, self.P), self.F.T) + self.Q
        return self.x[:, :7].copy()

    def update(self, rows: np.ndarray, measurements: np.ndarray) -> None:
        """Correct the states of tracks ``rows`` with ``(K, 7)`` boxes, as ``KalmanFilter3D.update``
        (heading made to agree with the prediction first, AB3DMOT's orientation correction)."""
        rows = np.asarray(rows, dtype=np.intp)
        if not len(rows):
            return
        x, P = self.x[rows], self.P[rows]
        z = np.asarray(measurements, dtype=np.float64).reshape(-1, 7).copy()
        xa = normalize_angle(x[:, ANGLE_IDX])
        za = normalize_angle(z[:, ANGLE_IDX])
        diff = np.abs(za - xa)
        xa = np.where((np.pi / 2.0 < diff) & (diff < 3.0 * np.pi / 2.0), normalize_angle(xa + np.pi), xa)
        xa = np.where(np.abs(za - xa) >= 3.0 * np.pi / 2.0, xa + np.where(za > 0, 2.0 * np.pi, -2.0 * np.pi), xa)
        x[:, ANGLE_IDX], z[:, ANGLE_IDX] = xa, za
        y = z - np.matmul(self.H, x[..., None])[..., 0]
        y[:, ANGLE_IDX] = normalize_angle(y[:, ANGLE_IDX])
        S = np.matmul(np.matmul(self.H, P), self.H.T) + self.R
        K = np.matmul(np.matmul(P, self.H.T), np.linalg.inv(S))
        x = x + np.matmul(K, y[..., None])[..., 0]
        x[:, ANGLE_IDX] = normalize_angle(x[:, ANGLE_IDX])
        self.x[rows] = x
        self.P[rows] = np.matmul(np.eye(10) - np.matmul(K, self.H), P)

    def boxes(self, rows: Optional[np.ndarray] = None) -> np.ndarray:
        return (self.x if rows is None else self.x[rows])[:, :7].copy()
