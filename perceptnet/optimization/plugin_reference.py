"""What the TensorRT pre- and post-processing plugins compute, in PyTorch (plan P3.1, ADR-010).

The executable specification of the four plugins, with their fixed shapes: inputs padded to a
capacity with a count beside them, outputs padded to their maximum with a count. The CUDA
plugins are tested against these functions, and these functions against the reference model
(``tests/test_plugin_reference.py``).

* :func:`pillarize`: the points in range, grouped by BEV cell. Pillars are ordered by cell
  index. When there are more than the cap, it keeps those with the most points (counts capped
  at T), equal counts by lower cell index. Within a pillar it keeps the first T points in input
  order. Same pillar sets as ``lidar_branch.points_to_pillars``.
* :func:`pfn_scatter`: the pillar feature net with BatchNorm folded into the linear layer, max
  over each pillar's points, scattered onto the BEV canvas. Padded slots would add the constant
  relu(b'), so it is added once for pillars with fewer than T points instead of over T rows.
* :func:`anchor_topk`: anchors scoring at least the threshold, best first, equal scores by lower
  anchor index, cut at K, decoded with the direction classifier. Same as ``decode_detections``
  before NMS.
* :func:`rotated_nms_gather`: greedy rotated-BEV NMS over the candidates in order, at most
  ``max_det`` kept, and each kept box's BEV feature vector.
"""

from __future__ import annotations

from typing import Dict

import torch

from perceptnet.geometry.rotated_torch import pairwise_bev_iou
from perceptnet.models.lidar_branch import apply_direction, decode_box_predictions, float32_reciprocal


def pillarize(points: torch.Tensor, n: int, cfg) -> Dict[str, torch.Tensor]:
    """``points`` ``(N_max, C)``, of which the first ``n`` are real. Returns ``slot`` (N_max,) the
    pillar slot of every point kept in a pillar, else -1; ``coords`` (P_max, 2) ``(iy, ix)``, -1
    past ``n_pillars``; ``count`` (P_max,) points kept per pillar (<= T); ``n_pillars``; and, as
    the plugin outputs them, ``order`` (N_max,) the point indices sorted by cell (out-of-range
    and padded points last) and ``start`` (P_max,) where each pillar's points begin in it."""
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    vx, vy = cfg.voxel_size[0], cfg.voxel_size[1]
    nx, ny = cfg.grid_size
    T, P_max = cfg.max_points_per_pillar, cfg.max_pillars
    dev = points.device
    real = torch.arange(len(points), device=dev) < n
    p = points.float()
    ok = real & (p[:, 0] >= x0) & (p[:, 0] < x1) & (p[:, 1] >= y0) & (p[:, 1] < y1) & (p[:, 2] >= z0) & (p[:, 2] < z1)
    ix = ((p[:, 0] - x0) * float32_reciprocal(vx)).floor().long().clamp(0, nx - 1)
    iy = ((p[:, 1] - y0) * float32_reciprocal(vy)).floor().long().clamp(0, ny - 1)
    cell = torch.where(ok, iy * nx + ix, torch.full_like(ix, nx * ny))     # out of range: past every cell
    order = torch.argsort(cell, stable=True)                               # by cell, input order within
    cells, counts = torch.unique_consecutive(cell[order], return_counts=True)
    if len(cells) and cells[-1] == nx * ny:
        cells, counts = cells[:-1], counts[:-1]
    kept_counts = counts.clamp(max=T)
    if len(cells) > P_max:                                                 # the densest, ties by cell index
        key = (T - kept_counts) * (nx * ny) + cells
        chosen = torch.sort(torch.argsort(key)[:P_max]).values             # back to cell order
    else:
        chosen = torch.arange(len(cells), device=dev)
    starts = torch.cumsum(counts, 0) - counts
    # slot of every sorted point: its run's slot if the run was kept and the point is among its first T
    run = torch.repeat_interleave(torch.arange(len(cells), device=dev), counts)
    rank = torch.arange(len(run), device=dev) - starts[run]
    run_slot = torch.full((len(cells),), -1, dtype=torch.long, device=dev)
    run_slot[chosen] = torch.arange(len(chosen), device=dev)
    sorted_slot = torch.where(rank < T, run_slot[run], torch.full_like(run, -1))
    slot = torch.full((len(points),), -1, dtype=torch.long, device=dev)
    slot[order[: len(run)]] = sorted_slot
    coords = torch.full((P_max, 2), -1, dtype=torch.long, device=dev)
    count = torch.zeros(P_max, dtype=torch.long, device=dev)
    start = torch.zeros(P_max, dtype=torch.long, device=dev)
    m = len(chosen)
    coords[:m, 0], coords[:m, 1] = cells[chosen] // nx, cells[chosen] % nx
    count[:m] = kept_counts[chosen]
    start[:m] = starts[chosen]
    return {"slot": slot, "coords": coords, "count": count, "start": start, "order": order, "n_pillars": m}


def fold_pfn(pfn) -> Dict[str, torch.Tensor]:
    """The pillar feature net's linear layer with its BatchNorm (inference statistics) folded in:
    ``y = x @ weight.T + bias``."""
    bn = pfn.norm
    scale = bn.weight / torch.sqrt(bn.running_var + bn.eps)
    return {"weight": pfn.linear.weight * scale[:, None], "bias": bn.bias - bn.running_mean * scale}


def pfn_scatter(points: torch.Tensor, pillars: Dict[str, torch.Tensor], folded: Dict[str, torch.Tensor], cfg,
                mask_after_relu: bool = False) -> torch.Tensor:
    """``(C, ny, nx)`` BEV canvas of :func:`pillarize`'s pillars."""
    nx, ny = cfg.grid_size
    T = cfg.max_points_per_pillar
    W, b = folded["weight"], folded["bias"]
    C = W.shape[0]
    canvas = torch.zeros((C, ny * nx), dtype=W.dtype, device=points.device)
    m = pillars["n_pillars"]
    if m == 0:
        return canvas.view(C, ny, nx)
    slot, coords, count = pillars["slot"], pillars["coords"][:m], pillars["count"][:m].to(W.dtype)
    kept = slot >= 0
    pts, s = points[kept].to(W.dtype), slot[kept]
    xyz = pts[:, :3]
    mean = torch.zeros((m, 3), dtype=W.dtype, device=points.device).index_add_(0, s, xyz) / count[:, None]
    vx, vy = cfg.voxel_size[0], cfg.voxel_size[1]
    cx = coords[:, 1].to(W.dtype) * vx + vx / 2 + cfg.pc_range[0]
    cy = coords[:, 0].to(W.dtype) * vy + vy / 2 + cfg.pc_range[1]
    center = [pts[:, 0] - cx[s], pts[:, 1] - cy[s]]
    if cfg.pfn_center_z:
        center.append(pts[:, 2] - (cfg.pc_range[2] + cfg.voxel_size[2] / 2))
    feats = torch.cat([pts, xyz - mean[s], torch.stack(center, 1)], 1)
    y = torch.relu(feats @ W.T + b)                                        # (kept points, C)
    out = torch.full((m, C), float("-inf"), dtype=W.dtype, device=points.device)
    out = out.scatter_reduce(0, s[:, None].expand(-1, C), y, reduce="amax")
    padded = count < T                                                     # padded slots: relu(b), or 0
    fill = torch.zeros_like(b) if mask_after_relu else torch.relu(b)
    out = torch.where(padded[:, None], torch.maximum(out, fill[None, :]), out)
    canvas[:, coords[:, 0] * nx + coords[:, 1]] = out.T
    return canvas.view(C, ny, nx)


def anchor_topk(cls_preds: torch.Tensor, box_preds: torch.Tensor, dir_preds, anchors: torch.Tensor,
                score_threshold: float, k: int, dir_offset: float = 0.78539, num_dir_bins: int = 2) -> Dict[str, torch.Tensor]:
    """Up to ``k`` candidates, best first (equal scores by lower anchor index), padded: ``boxes``
    (k, 7), ``scores`` (k,), ``labels`` (k,), ``anchor`` (k,) (-1 past ``n``), ``n``."""
    scores, labels = torch.sigmoid(cls_preds).max(dim=1)
    idx = torch.nonzero(scores >= score_threshold, as_tuple=True)[0]
    idx = idx[torch.sort(scores[idx], descending=True, stable=True).indices[:k]]
    n = len(idx)
    boxes = decode_box_predictions(box_preds[idx], anchors[idx])
    if dir_preds is not None:
        boxes = apply_direction(boxes, dir_preds[idx], dir_offset, num_dir_bins)
    out = {"boxes": torch.zeros((k, 7), device=anchors.device), "scores": torch.zeros(k, device=anchors.device),
           "labels": torch.full((k,), -1, dtype=torch.long, device=anchors.device),
           "anchor": torch.full((k,), -1, dtype=torch.long, device=anchors.device), "n": n}
    out["boxes"][:n], out["scores"][:n], out["labels"][:n], out["anchor"][:n] = boxes, scores[idx], labels[idx], idx
    return out


def rotated_nms_gather(cand: Dict[str, torch.Tensor], iou_threshold: float, max_det: int,
                       bev_features: torch.Tensor, cfg) -> Dict[str, torch.Tensor]:
    """Greedy NMS over the candidates in their order; ``keep`` (max_det,) candidate indices (-1 past
    ``n``) and ``features`` (max_det, C): the BEV features under each kept box's center."""
    n = cand["n"]
    keep = []
    if n:
        suppress = pairwise_bev_iou(cand["boxes"][:n]) > iou_threshold
        removed = torch.zeros(n, dtype=torch.bool, device=suppress.device)
        for i in range(n):
            if not removed[i]:
                keep.append(i)
                if len(keep) == max_det:
                    break
                removed |= suppress[i]
    C, H, W = bev_features.shape[-3:]
    out_keep = torch.full((max_det,), -1, dtype=torch.long, device=cand["boxes"].device)
    feats = torch.zeros((max_det, C), dtype=bev_features.dtype, device=bev_features.device)
    if keep:
        k = torch.as_tensor(keep, dtype=torch.long, device=out_keep.device)
        out_keep[: len(keep)] = k
        b = cand["boxes"][k]
        x0, y0, _, x1, y1, _ = cfg.pc_range
        ix = ((b[:, 0] - x0) / (x1 - x0) * W).long().clamp(0, W - 1)
        iy = ((b[:, 1] - y0) / (y1 - y0) * H).long().clamp(0, H - 1)
        feats[: len(keep)] = bev_features.reshape(C, H, W)[:, iy, ix].T
    return {"keep": out_keep, "n": len(keep), "features": feats}
