"""Build PerceptNet models from the YAML configs + checkpoints.

One place wires the branches together, so training, evaluation, the robustness
study and the ROS node all get the same model:

    lidar  = build_lidar(lidar_cfg, "checkpoints/pointpillars/pointpillars.pth", device)
    model  = build_perceptnet(lidar_cfg, fusion_cfg, lidar_ckpt, fusion_ckpt, device=device)
"""

from __future__ import annotations

import os
import re
import warnings
from pathlib import Path
from typing import Optional

import torch

from perceptnet.models.fusion import ROIFusionHead
from perceptnet.models.lidar_branch import PointPillars
from perceptnet.models.perceptnet import PerceptNet, parse_class_policy, parse_tracker_input


def build_lidar(lidar_cfg: dict, checkpoint=None, device="cpu", **overrides) -> PointPillars:
    """The LiDAR detector of the ``model:`` section (``type: pointpillars``, the default, or
    ``centerpillar``), optionally loading weights (eval mode)."""
    from perceptnet.training import build_lidar_model, load_model_weights

    model = build_lidar_model(lidar_cfg["model"], **overrides)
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


CAMERA_WEIGHTS_ENV = "PERCEPTNET_CAMERA_WEIGHTS"
_ULTRALYTICS_NAME = re.compile(r"^yolo(v\d+|\d+)[nslmx]\.pt$")    # fetched by Ultralytics by name


class CameraWeightsError(FileNotFoundError):
    """The camera weights a fusion head was trained with cannot be found (``make weights``)."""


def resolve_camera_weights(requested: Optional[str], meta: Optional[dict] = None,
                           fusion_checkpoint=None) -> Optional[str]:
    """Camera weights for a fusion head whose checkpoint metadata is ``meta`` (ADR-011).

    The head works only with the image features it was trained on. Its checkpoint records the
    camera weights' file name (``camera_weights``), their SHA-256 (``camera_weights_sha256``)
    and, from training, where they were (``camera_weights_path``; the released heads have no
    path). Weights given explicitly (``requested`` or ``$PERCEPTNET_CAMERA_WEIGHTS``) are used
    as they are, with a warning if they are not the recorded ones. Otherwise the recorded file
    is looked up at that path, next to the fusion checkpoint, in ``checkpoints/camera/`` and
    where ``make weights`` puts the released file with that SHA-256; a file counts only if its
    SHA-256 matches. Without a recorded SHA-256 (heads trained before v1.0.0) only the recorded
    path itself is used. An Ultralytics model name (``yolov8m.pt``) that is not found locally
    is returned as is, for Ultralytics to download. Anything else is an error: silently using
    other weights would feed the head features it never saw.
    """
    from perceptnet import weights as released

    meta = meta or {}
    recorded = meta.get("camera_weights")
    sha = meta.get("camera_weights_sha256")
    requested = requested or os.environ.get(CAMERA_WEIGHTS_ENV) or None
    if requested is not None:
        req, rec = Path(requested), Path(recorded or "")
        if sha and req.is_file():
            differs = released.file_sha256(req) != sha
        else:
            differs = bool(recorded) and (req.name != rec.name or (req.exists() and rec.exists()
                                                                   and req.resolve() != rec.resolve()))
        if differs:
            warnings.warn(f"camera weights {requested} are not the ones the fusion head was trained with "
                          f"({recorded}); its image features will not match training")
        return requested
    if not recorded:
        return None
    hint = meta.get("camera_weights_path") or (recorded if Path(recorded).parent != Path(".") else None)
    if sha is None:
        if hint and Path(hint).exists():
            return hint
        if _ULTRALYTICS_NAME.match(recorded):
            return recorded
        raise CameraWeightsError(f"the fusion head was trained with camera weights {recorded}, which are not "
                                 f"found here; pass them with --camera-weights (or ${CAMERA_WEIGHTS_ENV})")
    name = Path(recorded).name
    candidates = [Path(hint)] if hint else []
    if fusion_checkpoint is not None:
        candidates.append(Path(fusion_checkpoint).parent / name)
    candidates += [Path("checkpoints/camera") / name, released.REPO / "checkpoints" / "camera" / name]
    candidates.append(released.released_path(sha))
    mismatched = []
    for c in dict.fromkeys(c for c in candidates if c is not None):
        if c.is_file():
            if released.file_sha256(c) == sha:
                return str(c)
            mismatched.append(str(c))
    if _ULTRALYTICS_NAME.match(name) and not mismatched:
        return name
    found = f" ({', '.join(mismatched)} exist but differ)" if mismatched else ""
    raise CameraWeightsError(f"the camera weights the fusion head was trained with ({name}, SHA-256 {sha[:12]}...) "
                             f"were not found{found}: run `make weights` for the released models, or pass "
                             f"--camera-weights (or ${CAMERA_WEIGHTS_ENV})")


def state_dict_digest(state_dict) -> str:
    """SHA-256 over a state dict's names, shapes, dtypes and values: identifies weights however
    the file holding them was packaged (the release adds metadata, so file hashes change)."""
    import hashlib

    h = hashlib.sha256()
    for key in sorted(state_dict):
        t = state_dict[key].detach().cpu().contiguous()
        h.update(f"{key}:{tuple(t.shape)}:{t.dtype};".encode())
        h.update(t.reshape(-1).view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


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
    was trained with. A head trained with the camera can still run without it
    (zero-filled image features); a head trained without the camera never gets one.
    With ``camera_weights=None`` the camera is built from the recorded weights
    (:func:`resolve_camera_weights`; an error if they are not found), so the head
    always sees the features it was trained on. A warning says if the LiDAR weights
    are not the ones the head was trained on top of.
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
    if meta.get("lidar_weights_digest") and meta["lidar_weights_digest"] != state_dict_digest(lidar.state_dict()):
        warnings.warn("the LiDAR weights are not the ones this fusion head was trained on top of "
                      f"({meta.get('lidar_checkpoint')}); its refinements may not fit their proposals")
    camera = None
    if use_camera and meta.get("camera", True):
        camera = build_camera(fusion_cfg, device, resolve_camera_weights(camera_weights, meta, fusion_checkpoint))
    elif use_camera:
        warnings.warn("this fusion head was trained without images: running it without the camera")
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
    policy, no_camera = head_policy(fusion_cfg["fusion"], meta)
    tracker_input = head_tracker_input(fusion_cfg["fusion"], meta)
    classes = list(lidar_cfg.get("dataset", {}).get("classes", ("Car", "Pedestrian", "Cyclist")))
    net = PerceptNet.from_config(
        lidar, post, fusion_head=head, camera_branch=camera, fpn_level=cam_level,
        fpn_stride=fusion_cfg.get("camera", {}).get("fpn_stride", 8),
        score_fusion=fusion_cfg["fusion"].get("score_fusion", "geometric"),
        class_policy=parse_class_policy(policy, classes),
        no_camera=no_camera,
        tracker_input=parse_tracker_input(tracker_input, classes),
    )
    net.class_policy_source = meta.get("class_policy_source") if policy is meta.get("class_policy") else "config"
    net.tracker_input_source = (meta.get("tracker_input_source") if tracker_input is meta.get("tracker_input")
                                else "config")
    return net


def head_policy(fusion_section: dict, meta: dict):
    """The per-class policy and no-camera mode a head runs with: the config's when it names one
    (``{}``: none), otherwise the one recorded in the head's checkpoint, chosen on dev for that
    head (``scripts/set_fusion_policy.py``, plan A3), otherwise none. A policy is chosen for one
    head, so it travels with it: heads without one, like v1.0.0's, keep the plain scoring."""
    policy, no_camera = fusion_section.get("class_policy"), fusion_section.get("no_camera")
    if policy is None and meta.get("class_policy") is not None:
        policy = meta["class_policy"]
        no_camera = no_camera or meta.get("no_camera")
    return policy, no_camera or "head"


def head_tracker_input(fusion_section: dict, meta: dict):
    """What each class's tracker takes (plan A4b): the config's ``tracker_input`` when it names one
    (``{}``: the published detections for every class), otherwise the head's recorded one
    (``scripts/set_fusion_policy.py --tracker-input``), otherwise the published detections."""
    spec = fusion_section.get("tracker_input")
    return meta.get("tracker_input") if spec is None else spec
