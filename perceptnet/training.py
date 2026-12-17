"""Training plumbing shared by ``scripts/train_lidar.py`` and ``scripts/train_fusion.py``.

* :func:`build_pointpillars_config` — YAML ``model:`` section -> config dataclass.
* :class:`PointPillarsTargetCollator` — batches samples *and* assigns anchor targets.
  It runs inside DataLoader worker processes, so the CPU-bound BEV-IoU matching
  overlaps with the GPU step instead of stalling it.
* :func:`save_checkpoint` / :func:`load_checkpoint` — full training state (model,
  optimizer, scheduler, AMP scaler, epoch, step), written atomically, so a job killed
  by a cluster time limit resumes where it stopped (``--resume``).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import torch

from perceptnet.models.lidar_branch import (
    PointPillars,
    PointPillarsConfig,
    anchor_class_ids,
    feature_map_size,
    generate_anchors,
)
from perceptnet.models.target_assigner import AnchorTargetAssigner


def build_pointpillars_config(model_cfg: dict, **overrides) -> PointPillarsConfig:
    """Build the detector's config from a YAML ``model:`` dict (lists -> tuples): a
    :class:`PointPillarsConfig`, or with ``type: centerpillar`` a ``CenterPillarConfig``."""
    if model_type(model_cfg) == "centerpillar":
        from perceptnet.models.centerpillar import build_centerpillar_config

        return build_centerpillar_config(model_cfg, **overrides)
    merged = {k: v for k, v in {**model_cfg, **overrides}.items() if k != "type"}
    return PointPillarsConfig(**{k: (tuple(v) if isinstance(v, list) else v) for k, v in merged.items()})


def model_type(model_cfg: dict) -> str:
    kind = str((model_cfg or {}).get("type", "pointpillars")).lower()
    if kind not in ("pointpillars", "centerpillar"):
        raise ValueError(f"model.type must be pointpillars or centerpillar, got {kind!r}")
    return kind


def build_lidar_model(model_cfg: dict, **overrides):
    """The LiDAR detector the ``model:`` section describes (untrained)."""
    cfg = build_pointpillars_config(model_cfg, **overrides)
    if model_type(model_cfg) == "centerpillar":
        from perceptnet.models.centerpillar import CenterPillar

        return CenterPillar(cfg)
    return PointPillars(cfg)


def build_assigner(assigner_cfg: dict, cfg: PointPillarsConfig) -> AnchorTargetAssigner:
    """Assigner from the YAML ``assigner:`` section (per-class thresholds optional)."""
    a = dict(assigner_cfg or {})
    return AnchorTargetAssigner(
        pos_iou=a.get("pos_iou", 0.6), neg_iou=a.get("neg_iou", 0.45),
        class_pos_iou=a.get("class_pos_iou"), class_neg_iou=a.get("class_neg_iou"),
        dir_offset=cfg.dir_offset, num_dir_bins=cfg.num_dir_bins, iou_mode=a.get("iou_mode", "nearest"),
    )


class PointPillarsTargetCollator:
    """Collate KITTI samples and attach anchor targets for every sample.

    Output keys: ``frame_id``, ``points`` (list), ``boxes_3d`` / ``labels`` (lists),
    and stacked ``cls_targets (B, A)``, ``box_targets (B, A, 7)``, ``dir_targets (B, A)``.
    Anchors are fixed by the config, so they are built once per worker.
    """

    def __init__(self, cfg: PointPillarsConfig, assigner: AnchorTargetAssigner, class_aware: bool = True):
        self.cfg = cfg
        self.assigner = assigner
        self.class_aware = class_aware
        self._anchors = None
        self._anchor_classes = None

    def _ensure_anchors(self):
        if self._anchors is None:
            H, W = feature_map_size(self.cfg)
            self._anchors = generate_anchors(H, W, self.cfg)
            self._anchor_classes = anchor_class_ids(H, W, self.cfg) if self.class_aware else None

    def __call__(self, batch: List[Dict]) -> Dict:
        self._ensure_anchors()
        velocity = getattr(self.cfg, "velocity", False)
        if velocity and any("velocity" not in s for s in batch):
            raise ValueError("model.velocity is on, but the samples carry no velocity (a nuScenes dataset has them)")
        targets = [
            self.assigner.assign(self._anchors, s["boxes_3d"], s["labels"], self._anchor_classes,
                                 ignore_boxes=s.get("ignore_boxes"), ignore_labels=s.get("ignore_labels"),
                                 gt_velocity=s["velocity"] if velocity else None)
            for s in batch
        ]
        return {
            "frame_id": [s["frame_id"] for s in batch],
            "points": [s["points"] for s in batch],
            "boxes_3d": [s["boxes_3d"] for s in batch],
            "labels": [s["labels"] for s in batch],
            "cls_targets": torch.stack([t["cls_targets"] for t in targets]),
            "box_targets": torch.stack([t["box_targets"] for t in targets]),
            "dir_targets": torch.stack([t["dir_targets"] for t in targets]),
        }


@torch.no_grad()
def refresh_batchnorm(model, point_clouds, passes: int = 2) -> None:
    """Re-estimate every BatchNorm's running statistics as the plain average over ``point_clouds``
    (one batch, ``passes`` times). For overfitting checks only: a run of a few hundred steps leaves
    running statistics with a slow momentum (0.01) far from the data's, so the model in eval mode is
    not the model that was trained. CenterPillar's heads, with BatchNorm before every output, showed
    it first: 0 Car AP on the frames it had fitted, 100 with refreshed statistics (ADR-012)."""
    norms = [m for m in model.modules() if isinstance(m, torch.nn.modules.batchnorm._BatchNorm)]
    momenta = [m.momentum for m in norms]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None                      # cumulative average
    was_training = model.training
    model.train()
    for _ in range(passes):
        model(list(point_clouds))
    for m, momentum in zip(norms, momenta):
        m.momentum = momentum
    model.train(was_training)


def lidar_training_step(model, batch: Dict, loss_fn, device) -> Dict[str, torch.Tensor]:
    """Forward a collated batch and return the loss dict (no backward)."""
    from perceptnet.models.perceptnet import flatten_head

    out = model([p.to(device, non_blocking=True) for p in batch["points"]])
    cls_p, box_p, dir_p, _, _ = flatten_head(out, model.cfg)
    return loss_fn(
        cls_p.float(), box_p.float(), dir_p.float(),
        batch["cls_targets"].reshape(-1).to(device, non_blocking=True),
        batch["box_targets"].reshape(-1, getattr(model.cfg, "box_code_size", 7)).to(device, non_blocking=True),
        batch["dir_targets"].reshape(-1).to(device, non_blocking=True),
        batch_size=len(batch["points"]),
    )


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def save_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None,
                    epoch: int = 0, step: int = 0, extra: Optional[dict] = None) -> None:
    """Write the full training state atomically (temp file + rename)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scheduler": scheduler.state_dict() if scheduler is not None else None,
        "scaler": scaler.state_dict() if scaler is not None else None,
        "epoch": epoch,
        "step": step,
        "extra": extra or {},
    }
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(state, tmp)
    os.replace(tmp, path)


def load_checkpoint(path, model, optimizer=None, scheduler=None, scaler=None, map_location="cpu") -> dict:
    """Restore training state; returns the checkpoint dict (``epoch`` = epochs done).

    Also accepts a bare ``state_dict`` (weights-only file), in which case only the
    model is restored.
    """
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    if "model" not in ckpt:                       # weights-only file
        model.load_state_dict(ckpt)
        return {"epoch": 0, "step": 0, "extra": {}}
    model.load_state_dict(ckpt["model"])
    if optimizer is not None and ckpt.get("optimizer") is not None:
        optimizer.load_state_dict(ckpt["optimizer"])
    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])
    if scaler is not None and ckpt.get("scaler") is not None:
        scaler.load_state_dict(ckpt["scaler"])
    return ckpt


def source_version(repo: Path) -> dict:
    """The code a run used: ``git`` in a clone, else ``.sync_info.json`` that
    ``cluster/explorer/sync.sh`` writes next to the synced tree (which has no ``.git``)."""
    import json
    import subprocess

    try:
        commit = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True,
                                text=True, check=True).stdout.strip()
        dirty = bool(subprocess.run(["git", "-C", str(repo), "status", "--porcelain"], capture_output=True,
                                    text=True, check=True).stdout.strip())
        return {"commit": commit, "dirty": dirty}
    except (OSError, subprocess.CalledProcessError):
        info = Path(repo) / ".sync_info.json"
        return json.loads(info.read_text()) if info.exists() else {"commit": None, "dirty": None}


def file_sha256(path) -> Optional[str]:
    """SHA-256 of a file, None if there is no such file."""
    from perceptnet import weights

    return weights.file_sha256(path) if Path(path).is_file() else None


def run_manifest(repo: Path, cfg_dict: dict, seed: int, splits: Dict[str, str], extra: Optional[dict] = None) -> dict:
    """What a training run depends on, stored in its checkpoints and ``run.json`` (ADR-009):
    code version, seed, a hash of the full config, and hashes of the split files used."""
    import hashlib
    import json

    from perceptnet.data.kitti_dataset import SPLITS_DIR

    def split_hash(name):
        path = Path(name) if Path(name).is_file() else SPLITS_DIR / f"{name}.txt"
        return file_sha256(path)

    config_hash = hashlib.sha256(json.dumps(cfg_dict, sort_keys=True, default=str).encode()).hexdigest()
    return {"code": source_version(repo), "seed": int(seed), "config_sha256": config_hash,
            "splits": {role: {"name": str(name), "sha256": split_hash(name)} for role, name in splits.items()},
            "torch": torch.__version__, **(extra or {})}


def rng_state() -> dict:
    state = {"torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def restore_rng_state(state: Optional[dict]) -> None:
    """Restore :func:`rng_state`. Checkpoints are loaded with ``map_location`` on the training
    device, which moves these byte tensors there too; the setters take CPU byte tensors."""
    if not state:
        return
    torch.set_rng_state(torch.as_tensor(state["torch"]).to("cpu", torch.uint8))
    if "cuda" in state and torch.cuda.is_available() and len(state["cuda"]) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([torch.as_tensor(s).to("cpu", torch.uint8) for s in state["cuda"]])


def load_model_weights(path, model, map_location="cpu"):
    """Load weights from either a full checkpoint or a bare state_dict."""
    ckpt = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt)
    return model


def class_list(cfg_dict: dict) -> Sequence[str]:
    return tuple(cfg_dict.get("dataset", {}).get("classes", ("Car", "Pedestrian", "Cyclist")))


# --------------------------------------------------------------------------- #
# Fusion head: proposal targets and loss
# --------------------------------------------------------------------------- #
def jitter_boxes(boxes: torch.Tensor, copies: int, std: Sequence[float], generator=None) -> torch.Tensor:
    """``copies`` noisy versions of each box (extra training proposals).

    ``std`` = (x, y, z in metres, dx, dy, dz as relative scale, heading in radians).
    Gives the head proposals of varying quality around every GT, so it learns to
    re-score and correct boxes even when the trained LiDAR branch's proposals on its
    own training frames are already near-perfect.
    """
    if copies <= 0 or len(boxes) == 0:
        return boxes.new_zeros((0, 7))
    b = boxes.repeat_interleave(copies, dim=0).clone()
    s = torch.as_tensor(std, dtype=b.dtype, device=b.device)
    noise = torch.randn(b.shape, generator=generator, dtype=b.dtype).to(b.device) * s
    b[:, :3] += noise[:, :3]
    b[:, 3:6] *= torch.exp(noise[:, 3:6])
    b[:, 6] += noise[:, 6]
    return b


SCORE_TARGETS = ("binary", "iou")


def fusion_targets(proposals: torch.Tensor, gt_boxes: torch.Tensor, gt_labels: torch.Tensor,
                   num_classes: int, fg_iou: Sequence[float], bg_iou: Sequence[float],
                   score_target: str = "binary", iou_ramp: Sequence[float] = (0.25, 0.75)) -> dict:
    """Classification / regression targets for second-stage proposals.

    Each proposal takes the GT with the highest 3D IoU. Above that GT's class
    ``fg_iou`` it is foreground (regressed toward the GT); below ``bg_iou`` it is
    background; in between it is ignored. Background proposals are what teach the
    head to *reject* LiDAR false positives.

    ``score_target`` sets the class target. ``"binary"``: 1 for the matched GT's class
    on foreground, all zero on background (v1.0 to v1.2's heads). ``"iou"`` (plan A9):
    the matched GT's class gets ``clamp((IoU - lo) / (hi - lo), 0, 1)`` with
    ``iou_ramp = (lo, hi)`` (OpenPCDet's ``roi_iou``), the others 0, and no proposal is
    ignored, so the score learns how well the box overlaps the object. Box regression
    still uses ``fg_iou``.
    """
    if score_target not in SCORE_TARGETS:
        raise ValueError(f"score_target must be one of {SCORE_TARGETS}, got {score_target!r}")
    from perceptnet.geometry.rotated_torch import iou_3d_cross
    from perceptnet.models.target_assigner import encode_box_residuals

    n = len(proposals)
    dev = proposals.device
    cls_target = torch.zeros((n, num_classes), device=dev)
    cls_weight = torch.ones(n, device=dev)
    reg_mask = torch.zeros(n, dtype=torch.bool, device=dev)
    reg_target = torch.zeros((n, 7), device=dev)
    if n == 0 or len(gt_boxes) == 0:
        return {"cls_target": cls_target, "cls_weight": cls_weight, "reg_mask": reg_mask, "reg_target": reg_target}
    props = proposals.detach().float()
    gt = torch.as_tensor(gt_boxes, dtype=torch.float32).to(dev)
    labels = torch.as_tensor(gt_labels, dtype=torch.long).to(dev)
    iou = iou_3d_cross(props, gt)                     # batched exact 3D IoU on the proposals' device
    best_iou, best_gt = iou.max(dim=1)
    matched_cls = labels[best_gt]
    fg_thr = torch.as_tensor(fg_iou, dtype=torch.float32, device=dev)[matched_cls]
    bg_thr = torch.as_tensor(bg_iou, dtype=torch.float32, device=dev)[matched_cls]
    fg = best_iou >= fg_thr
    if score_target == "iou":
        lo, hi = float(iou_ramp[0]), float(iou_ramp[1])
        if not hi > lo:
            raise ValueError(f"iou_ramp must rise, got {list(iou_ramp)}")
        rows = torch.arange(n, device=dev)
        cls_target[rows, matched_cls] = ((best_iou - lo) / (hi - lo)).clamp(0.0, 1.0)
    else:
        ignore = (best_iou >= bg_thr) & ~fg
        cls_target[fg, matched_cls[fg]] = 1.0
        cls_weight[ignore] = 0.0
    reg_mask = fg
    if fg.any():
        reg_target[fg] = encode_box_residuals(gt[best_gt[fg]], props[fg])
    return {"cls_target": cls_target, "cls_weight": cls_weight, "reg_mask": reg_mask, "reg_target": reg_target}


def fusion_loss(fused: dict, targets: dict, box_weight: float = 1.0,
                pos_weight: Optional[Sequence[float]] = None) -> Dict[str, torch.Tensor]:
    """Sigmoid BCE over non-ignored proposals + sin-difference smooth-L1 on foreground.

    ``pos_weight`` (one per class) scales each class's positive term, so a rare class's
    output is not trained mostly as "no" (BCE ``pos_weight``; None = 1 for every class).
    """
    import torch.nn.functional as F

    from perceptnet.models.losses import add_sin_difference, smooth_l1_loss

    logits = fused["cls_logits"]
    dev = logits.device
    w = targets["cls_weight"].to(dev)
    pw = None if pos_weight is None else torch.as_tensor(pos_weight, dtype=logits.dtype, device=dev)
    bce = F.binary_cross_entropy_with_logits(logits, targets["cls_target"].to(dev), reduction="none",
                                             pos_weight=pw).sum(1)
    cls_loss = (bce * w).sum() / w.sum().clamp(min=1.0)
    mask = targets["reg_mask"].to(dev)
    if mask.any():
        p, t = add_sin_difference(fused["box_refine"][mask], targets["reg_target"].to(dev)[mask])
        box_loss = smooth_l1_loss(p, t, reduction="mean")
    else:
        box_loss = fused["box_refine"].sum() * 0.0
    return {"loss": cls_loss + box_weight * box_loss, "cls_loss": cls_loss, "box_loss": box_loss,
            "num_fg": mask.sum()}
