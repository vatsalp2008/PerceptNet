"""Build PerceptNet models from the YAML configs + checkpoints.

One place wires the branches together, so training, evaluation, the robustness
study and the ROS node all get the same model:

    lidar  = build_lidar(lidar_cfg, "checkpoints/pointpillars/pointpillars.pth", device)
    model  = build_perceptnet(lidar_cfg, fusion_cfg, lidar_ckpt, fusion_ckpt, device=device)
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Optional

import torch

from perceptnet.models.fusion import ROIFusionHead
from perceptnet.models.lidar_branch import PointPillars
from perceptnet.models.perceptnet import PerceptNet


def build_lidar(lidar_cfg: dict, checkpoint=None, device="cpu", **overrides) -> PointPillars:
    """PointPillars from the ``model:`` section, optionally loading weights (eval mode)."""
    from perceptnet.training import build_pointpillars_config, load_model_weights

    model = PointPillars(build_pointpillars_config(lidar_cfg["model"], **overrides))
    if checkpoint is not None:
        if not Path(checkpoint).exists():
            raise FileNotFoundError(f"LiDAR checkpoint not found: {checkpoint}")
        load_model_weights(checkpoint, model, map_location="cpu")
    return model.to(device).eval()


def build_camera(fusion_cfg: dict, device="cpu", weights: Optional[str] = None):
    """YOLO v8 camera branch with the FPN hook (frozen; used as a feature extractor)."""
    from perceptnet.models.camera_branch import CameraBranch

    cam_cfg = fusion_cfg.get("camera", {})
    return CameraBranch(weights or cam_cfg.get("weights", "yolov8m.pt"), device=str(device),
                        half=cam_cfg.get("half", False))


def resolve_camera_weights(requested: Optional[str], recorded: Optional[str]) -> Optional[str]:
    """Camera weights to use with a fusion head trained on ``recorded`` (see build_perceptnet)."""
    if not recorded:
        return requested
    if requested is None:
        # a bare model name ("yolov8m.pt") is fetched by ultralytics; a path must exist here
        if Path(recorded).parent == Path(".") or Path(recorded).exists():
            return recorded
        warnings.warn(f"the fusion head was trained with camera weights {recorded}, which are not found here; "
                      "using the config's weights, so image features will not match training")
        return None
    if Path(requested).name != Path(recorded).name or (Path(requested).exists() and Path(recorded).exists()
                                                       and Path(requested).resolve() != Path(recorded).resolve()):
        warnings.warn(f"camera weights {requested} differ from the ones the fusion head was trained with ({recorded})")
    return requested


def probe_image_channels(camera, level: str = "p3") -> int:
    """Channel count of the camera FPN level (192 for yolov8m P3, 64 for yolov8n)."""
    feats = camera.features_from_tensor(torch.zeros(3, 64, 64))
    return int(feats[level].shape[1])


def build_fusion_head(fusion_cfg: dict, lidar_channels: int, image_channels: int) -> ROIFusionHead:
    f = fusion_cfg["fusion"]
    return ROIFusionHead(
        lidar_channels=lidar_channels, image_channels=image_channels, roi_size=f.get("roi_size", 7),
        lidar_feat_dim=f.get("lidar_feat_dim", 128), image_feat_dim=f.get("image_feat_dim", 64),
        num_classes=f.get("num_classes", 3),
    )


def build_perceptnet(
    lidar_cfg: dict,
    fusion_cfg: Optional[dict] = None,
    lidar_checkpoint=None,
    fusion_checkpoint=None,
    use_camera: bool = True,
    camera_weights: Optional[str] = None,
    device="cpu",
    lidar_overrides: Optional[dict] = None,
) -> PerceptNet:
    """Full model. ``fusion_cfg=None`` gives the LiDAR-only detector.

    The fusion checkpoint records the image-channel count and the camera weights it
    was trained with. A head trained with the camera can still be evaluated without it
    (zero-filled image features) and vice versa; and with ``camera_weights=None`` the
    camera is built from the recorded weights, so evaluation always feeds the head
    the features it was trained on (it warns if they cannot be found or if explicit
    ``camera_weights`` differ).
    """
    lidar = build_lidar(lidar_cfg, lidar_checkpoint, device, **(lidar_overrides or {}))
    post = lidar_cfg.get("postprocess", {})
    if fusion_cfg is None:
        return PerceptNet.from_config(lidar, post)

    meta = {}
    state = None
    if fusion_checkpoint is not None:
        ckpt = torch.load(fusion_checkpoint, map_location="cpu", weights_only=False)
        state = ckpt["model"] if "model" in ckpt else ckpt
        meta = ckpt.get("extra", {}) if isinstance(ckpt, dict) else {}
    camera = None
    if use_camera:
        camera = build_camera(fusion_cfg, device, resolve_camera_weights(camera_weights, meta.get("camera_weights")))
    cam_level = fusion_cfg.get("camera", {}).get("fpn_level", "p3")
    image_channels = meta.get("image_channels")
    if image_channels is None:
        cfg_ch = fusion_cfg["fusion"].get("image_channels", "auto")
        image_channels = probe_image_channels(camera, cam_level) if camera is not None and cfg_ch == "auto" \
            else int(cfg_ch if cfg_ch != "auto" else 192)
    head = build_fusion_head(fusion_cfg, lidar.backbone.out_channels, image_channels)
    if state is not None:
        head.load_state_dict(state)
    head = head.to(device).eval()
    return PerceptNet.from_config(
        lidar, post, fusion_head=head, camera_branch=camera, fpn_level=cam_level,
        fpn_stride=fusion_cfg.get("camera", {}).get("fpn_stride", 8),
        score_fusion=fusion_cfg["fusion"].get("score_fusion", "geometric"),
    )
