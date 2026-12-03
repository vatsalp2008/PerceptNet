"""Batched rotated-rectangle BEV intersection in PyTorch (any device).

The same exact Sutherland-Hodgman clipping as :mod:`perceptnet.geometry.iou`, but run
for thousands of box pairs at once as tensor ops, so rotated NMS needs no Python loop
over pairs. Polygons are kept as fixed-size vertex arrays plus a count: clipping a
convex polygon by one half-plane adds at most one vertex, so a rectangle clipped by
the four edges of another has at most 8.
"""

from __future__ import annotations

import torch

_MAX_VERTS = 8


def bev_corners(boxes: torch.Tensor) -> torch.Tensor:
    """``(N, 7)`` LiDAR boxes -> ``(N, 4, 2)`` BEV corners, counter-clockwise."""
    x, y, dx, dy, r = boxes[:, 0], boxes[:, 1], boxes[:, 3], boxes[:, 4], boxes[:, 6]
    c, s = torch.cos(r)[:, None], torch.sin(r)[:, None]
    sx = boxes.new_tensor([0.5, -0.5, -0.5, 0.5])
    sy = boxes.new_tensor([0.5, 0.5, -0.5, -0.5])
    lx, ly = sx * dx[:, None], sy * dy[:, None]
    return torch.stack([x[:, None] + lx * c - ly * s, y[:, None] + lx * s + ly * c], dim=-1)


def _cross(o: torch.Tensor, a: torch.Tensor, p: torch.Tensor) -> torch.Tensor:
    """z of (a - o) x (p - o): >= 0 when p is left of (on) the directed edge o -> a."""
    return (a[..., 0] - o[..., 0]) * (p[..., 1] - o[..., 1]) - (a[..., 1] - o[..., 1]) * (p[..., 0] - o[..., 0])


def intersection_area(poly_a: torch.Tensor, poly_b: torch.Tensor) -> torch.Tensor:
    """Areas of ``poly_a[k] ∩ poly_b[k]`` for ``(K, 4, 2)`` CCW rectangles -> ``(K,)``."""
    K = poly_a.shape[0]
    if K == 0:
        return poly_a.new_zeros(0)
    pts = poly_a.new_zeros(K, _MAX_VERTS, 2)
    pts[:, :4] = poly_a
    n = torch.full((K,), 4, dtype=torch.long, device=poly_a.device)
    slots = torch.arange(_MAX_VERTS, device=poly_a.device)
    for e in range(4):
        a, b = poly_b[:, e][:, None, :], poly_b[:, (e + 1) % 4][:, None, :]
        valid = slots[None, :] < n[:, None]
        prev_idx = (slots[None, :] - 1) % n.clamp(min=1)[:, None]
        prev = torch.gather(pts, 1, prev_idx[..., None].expand(-1, -1, 2))
        s_cur, s_prev = _cross(a, b, pts), _cross(a, b, prev)
        cur_in, prev_in = s_cur >= 0, s_prev >= 0
        t = (s_prev / torch.where(s_prev - s_cur == 0, torch.ones_like(s_cur), s_prev - s_cur))[..., None]
        crossing = prev + t * (pts - prev)
        # per input vertex, in order: [edge crossing if the side changes, the vertex if inside]
        cand = torch.stack([crossing, pts], dim=2).reshape(K, 2 * _MAX_VERTS, 2)
        keep = torch.stack([valid & (cur_in ^ prev_in), valid & cur_in], dim=2).reshape(K, 2 * _MAX_VERTS)
        order = torch.argsort((~keep).to(torch.int8), dim=1, stable=True)[:, :_MAX_VERTS]
        pts = torch.gather(cand, 1, order[..., None].expand(-1, -1, 2))
        n = keep.sum(dim=1).clamp(max=_MAX_VERTS)
    valid = slots[None, :] < n[:, None]
    nxt = torch.gather(pts, 1, ((slots[None, :] + 1) % n.clamp(min=1)[:, None])[..., None].expand(-1, -1, 2))
    cross = pts[..., 0] * nxt[..., 1] - pts[..., 1] * nxt[..., 0]
    area = 0.5 * (cross * valid).sum(dim=1)
    return torch.where(n >= 3, area.abs(), torch.zeros_like(area))


def pairwise_bev_iou(boxes: torch.Tensor, candidates_only: bool = True) -> torch.Tensor:
    """``(N, N)`` rotated BEV IoU of ``(N, 7)`` boxes among themselves.

    Only pairs whose axis-aligned bounds overlap are clipped (the rest are 0 by
    construction), so a frame's few hundred NMS candidates cost one batched call.
    """
    N = boxes.shape[0]
    iou = boxes.new_zeros(N, N)
    if N < 2:
        return iou
    corners = bev_corners(boxes)
    lo, hi = corners.min(dim=1).values, corners.max(dim=1).values
    near = ((lo[:, None, 0] <= hi[None, :, 0]) & (lo[None, :, 0] <= hi[:, None, 0])
            & (lo[:, None, 1] <= hi[None, :, 1]) & (lo[None, :, 1] <= hi[:, None, 1]))
    near = torch.triu(near, diagonal=1) if candidates_only else near
    i, j = torch.nonzero(near, as_tuple=True)
    if len(i) == 0:
        return iou
    inter = intersection_area(corners[i], corners[j])
    area = boxes[:, 3] * boxes[:, 4]
    union = area[i] + area[j] - inter
    vals = torch.where(union > 0, inter / union, torch.zeros_like(inter))
    iou[i, j] = vals
    iou[j, i] = vals
    return iou


def _near_pairs(ca: torch.Tensor, cb: torch.Tensor):
    """Index pairs (i, j) whose BEV axis-aligned bounds overlap."""
    lo_a, hi_a = ca.min(dim=1).values, ca.max(dim=1).values
    lo_b, hi_b = cb.min(dim=1).values, cb.max(dim=1).values
    near = ((lo_a[:, None, 0] <= hi_b[None, :, 0]) & (lo_b[None, :, 0] <= hi_a[:, None, 0])
            & (lo_a[:, None, 1] <= hi_b[None, :, 1]) & (lo_b[None, :, 1] <= hi_a[:, None, 1]))
    return torch.nonzero(near, as_tuple=True)


def iou_3d_cross(boxes_a: torch.Tensor, boxes_b: torch.Tensor) -> torch.Tensor:
    """``(A, B)`` 3D IoU between two sets of ``(N, 7)`` LiDAR boxes (rotated BEV overlap
    times vertical overlap), on the boxes' device; the batched counterpart of
    :func:`perceptnet.geometry.iou.iou_3d`."""
    A, B = boxes_a.shape[0], boxes_b.shape[0]
    iou = boxes_a.new_zeros(A, B)
    if A == 0 or B == 0:
        return iou
    i, j = _near_pairs(bev_corners(boxes_a), bev_corners(boxes_b))
    if len(i) == 0:
        return iou
    a, b = boxes_a[i], boxes_b[j]
    inter_bev = intersection_area(bev_corners(a), bev_corners(b))
    top = torch.minimum(a[:, 2] + a[:, 5] / 2, b[:, 2] + b[:, 5] / 2)
    bottom = torch.maximum(a[:, 2] - a[:, 5] / 2, b[:, 2] - b[:, 5] / 2)
    inter = inter_bev * (top - bottom).clamp(min=0)
    union = a[:, 3] * a[:, 4] * a[:, 5] + b[:, 3] * b[:, 4] * b[:, 5] - inter
    iou[i, j] = torch.where(union > 0, inter / union, torch.zeros_like(inter))
    return iou
