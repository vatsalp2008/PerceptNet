"""Splits, FOV filtering, KITTI result files, training plumbing, and an overfit check."""

import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from perceptnet.data.calibration import boxes_camera_to_lidar, boxes_lidar_to_camera
from perceptnet.data.kitti_dataset import KITTIDataset, load_kitti_labels, read_split
from perceptnet.evaluation.robustness_study import camera_dropout, lidar_drop
from perceptnet.evaluation.runner import detections_to_anno, write_kitti_label_file
from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig
from perceptnet.models.losses import PointPillarsLoss
from perceptnet.training import (
    PointPillarsTargetCollator,
    build_assigner,
    fusion_loss,
    fusion_targets,
    jitter_boxes,
    lidar_training_step,
    load_checkpoint,
    save_checkpoint,
)

FIXTURE = Path(__file__).parent / "fixtures" / "mini_kitti"
FIXTURE_RANGE = (0.0, -12.8, -3.0, 32.0, 12.8, 1.0)


# --------------------------------------------------------------------------- #
# Data
# --------------------------------------------------------------------------- #
def test_standard_split_sizes_and_disjoint():
    train, val = read_split("train"), read_split("val")
    assert (len(train), len(val)) == (3712, 3769)
    assert not set(train) & set(val)
    assert len(set(train) | set(val)) == 7481


def test_fov_filter_keeps_only_points_in_image():
    full = KITTIDataset(FIXTURE, fov_only=False, load_image=False)[0]
    fov = KITTIDataset(FIXTURE, fov_only=True, load_image=False)[0]
    assert 0 < len(fov["points"]) < len(full["points"])
    _, _, mask = fov["calib"].project_lidar_to_image(fov["points"][:, :3].numpy(), fov["image_shape"])
    assert mask.all()


def test_pc_range_drops_outside_boxes():
    s = KITTIDataset(FIXTURE, load_image=False, pc_range=(0.0, -12.8, -3.0, 20.0, 12.8, 1.0))[0]
    assert (s["boxes_3d"][:, 0] < 20.0).all() and len(s["boxes_3d"]) == 2      # the 28 m car is out
    assert (s["points"][:, 0] < 20.0).all()


def test_annotation_keeps_dontcare_without_box():
    ann = KITTIDataset(FIXTURE, load_image=False).get_annotation("000000")
    assert list(ann["name"]) == ["Car", "Car", "Pedestrian", "DontCare"]
    assert np.isnan(ann["boxes_lidar"][3]).all() and not np.isnan(ann["boxes_lidar"][:3]).any()
    assert ann["image_shape"] == (375, 1242)


def test_lidar_camera_box_roundtrip():
    ds = KITTIDataset(FIXTURE, load_image=False)
    calib = ds.get_calib("000000")
    cam = np.stack([lbl.box_cam for lbl in load_kitti_labels(FIXTURE / "training" / "label_2" / "000000.txt")])
    back = boxes_lidar_to_camera(boxes_camera_to_lidar(cam, calib), calib)
    assert np.allclose(back[:, :6], cam[:, :6], atol=1e-6)
    assert np.allclose(np.sin(back[:, 6] - cam[:, 6]), 0, atol=1e-6)


def test_kitti_result_file_roundtrip(tmp_path):
    ds = KITTIDataset(FIXTURE, load_image=False)
    s = ds[0]
    anno = detections_to_anno(s["boxes_3d"], torch.tensor([0.9, 0.8, 0.7]), s["labels"], s["calib"],
                              s["image_shape"], ("Car", "Pedestrian", "Cyclist"))
    write_kitti_label_file(tmp_path / "000000.txt", anno, s["calib"])
    rows = load_kitti_labels(tmp_path / "000000.txt")
    assert [r.type for r in rows] == ["Car", "Car", "Pedestrian"]
    back = boxes_camera_to_lidar(np.stack([r.box_cam for r in rows]), s["calib"])
    assert np.allclose(back[:, :6], s["boxes_3d"][:, :6].numpy(), atol=1e-3)


def test_detections_outside_image_dropped():
    s = KITTIDataset(FIXTURE, load_image=False)[0]
    behind = torch.tensor([[-10.0, 0.0, -1.0, 3.9, 1.6, 1.56, 0.0]])
    anno = detections_to_anno(torch.cat([s["boxes_3d"], behind]), torch.ones(4), torch.zeros(4, dtype=torch.long),
                              s["calib"], s["image_shape"], ("Car", "Pedestrian", "Cyclist"))
    assert len(anno["name"]) == 3


def test_robustness_transforms_are_deterministic_per_frame():
    s = KITTIDataset(FIXTURE, load_image=False)[0]
    a, b = lidar_drop(0.5, seed=0)(s), lidar_drop(0.5, seed=0)(s)
    assert torch.equal(a["points"], b["points"]) and len(a["points"]) < len(s["points"])
    assert camera_dropout({"image": torch.zeros(1)})["image"] is None


# --------------------------------------------------------------------------- #
# Training plumbing
# --------------------------------------------------------------------------- #
def test_collator_targets_shapes_and_step():
    cfg = PointPillarsConfig(pc_range=FIXTURE_RANGE)
    ds = KITTIDataset(FIXTURE, load_image=False, pc_range=FIXTURE_RANGE)
    batch = PointPillarsTargetCollator(cfg, build_assigner({}, cfg))([ds[0], ds[1]])
    A = batch["cls_targets"].shape[1]
    assert batch["cls_targets"].shape == (2, A) and batch["box_targets"].shape == (2, A, 7)
    assert (batch["cls_targets"] >= 0).sum() >= 5                       # every GT gets positives
    losses = lidar_training_step(PointPillars(cfg), batch, PointPillarsLoss(), torch.device("cpu"))
    assert torch.isfinite(losses["loss"])


def test_checkpoint_resume_restores_state(tmp_path):
    model = torch.nn.Linear(3, 2)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-2)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=1e-2, total_steps=10)
    model(torch.ones(1, 3)).sum().backward()
    opt.step()
    sched.step()
    save_checkpoint(tmp_path / "last.pth", model, opt, sched, epoch=3, step=7)
    m2 = torch.nn.Linear(3, 2)
    o2 = torch.optim.AdamW(m2.parameters(), lr=1e-2)
    s2 = torch.optim.lr_scheduler.OneCycleLR(o2, max_lr=1e-2, total_steps=10)
    ck = load_checkpoint(tmp_path / "last.pth", m2, o2, s2)
    assert (ck["epoch"], ck["step"]) == (3, 7)
    assert torch.equal(m2.weight, model.weight)
    assert s2.get_last_lr() == sched.get_last_lr()
    assert o2.state_dict()["state"][0]["step"] == opt.state_dict()["state"][0]["step"]


def test_fusion_targets_fg_bg_ignore():
    gt = torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0.0]])
    props = torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0.0],     # IoU 1   -> fg
                          [11.2, 0, -1, 3.9, 1.6, 1.56, 0.0],     # IoU ~0.53 -> ignore for Car
                          [30.0, 0, -1, 3.9, 1.6, 1.56, 0.0]])    # IoU 0   -> bg
    t = fusion_targets(props, gt, torch.tensor([0]), 3, [0.6, 0.5, 0.5], [0.45, 0.35, 0.35])
    assert t["cls_target"][0].tolist() == [1.0, 0.0, 0.0] and t["reg_mask"].tolist() == [True, False, False]
    assert t["cls_weight"].tolist() == [1.0, 0.0, 1.0] and t["cls_target"][2].sum() == 0
    fused = {"cls_logits": torch.zeros(3, 3, requires_grad=True), "box_refine": torch.zeros(3, 7, requires_grad=True)}
    loss = fusion_loss(fused, t)
    loss["loss"].backward()
    assert torch.isfinite(loss["loss"]) and fused["cls_logits"].grad[1].abs().sum() == 0   # ignored row


def test_fusion_targets_iou_score_target():
    """A9: the class target rises with the proposal's IoU from 0.25 to 0.75; nothing is ignored."""
    from perceptnet.geometry.rotated_torch import iou_3d_cross

    gt = torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0.0], [20.0, 5, -1, 0.8, 0.6, 1.73, 0.0]])
    props = torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0.0],     # IoU 1 with the car -> 1
                          [11.2, 0, -1, 3.9, 1.6, 1.56, 0.0],     # IoU ~0.53 -> ~0.56 (ignored if binary)
                          [20.2, 5, -1, 0.8, 0.6, 1.73, 0.0],     # pedestrian, IoU ~0.6
                          [30.0, 0, -1, 3.9, 1.6, 1.56, 0.0]])    # IoU 0 -> 0
    labels = torch.tensor([0, 1])
    t = fusion_targets(props, gt, labels, 3, [0.6, 0.5, 0.5], [0.45, 0.35, 0.35], "iou", [0.25, 0.75])
    iou = iou_3d_cross(props, gt).max(dim=1).values
    want = ((iou - 0.25) / 0.5).clamp(0, 1)
    assert torch.allclose(t["cls_target"][[0, 1], 0], want[[0, 1]]) and t["cls_target"][[0, 1], 1:].sum() == 0
    assert torch.allclose(t["cls_target"][2, 1], want[2]) and t["cls_target"][2, [0, 2]].sum() == 0
    assert t["cls_target"][3].sum() == 0 and t["cls_weight"].tolist() == [1.0] * 4
    assert 0.0 < float(t["cls_target"][1, 0]) < 1.0
    # box regression still uses fg_iou, exactly as with the binary target
    b = fusion_targets(props, gt, labels, 3, [0.6, 0.5, 0.5], [0.45, 0.35, 0.35])
    assert t["reg_mask"].tolist() == b["reg_mask"].tolist() and torch.equal(t["reg_target"], b["reg_target"])
    fused = {"cls_logits": torch.zeros(4, 3, requires_grad=True), "box_refine": torch.zeros(4, 7, requires_grad=True)}
    loss = fusion_loss(fused, t)
    loss["loss"].backward()
    assert torch.isfinite(loss["loss"]) and fused["cls_logits"].grad[1].abs().sum() > 0   # counted, not ignored
    with pytest.raises(ValueError, match="score_target"):
        fusion_targets(props, gt, labels, 3, [0.6, 0.5, 0.5], [0.45, 0.35, 0.35], "soft")
    with pytest.raises(ValueError, match="iou_ramp"):
        fusion_targets(props, gt, labels, 3, [0.6, 0.5, 0.5], [0.45, 0.35, 0.35], "iou", [0.5, 0.5])


def test_jitter_boxes_shape_and_spread():
    gt = torch.tensor([[10.0, 0, -1, 3.9, 1.6, 1.56, 0.0]])
    j = jitter_boxes(gt, 50, [0.25, 0.25, 0.1, 0.08, 0.08, 0.08, 0.15], torch.Generator().manual_seed(0))
    assert j.shape == (50, 7) and (j[:, 3:6] > 0).all()
    assert 0.1 < j[:, 0].std() < 0.5


@pytest.mark.slow
def test_lidar_pipeline_overfits_fixture(tmp_path, monkeypatch):
    """End-to-end: train on the two fixture frames, then the official-protocol
    evaluator (exact interpolation) must score them near 100 AP. Catches any break
    between target assignment, the loss, decoding, NMS and evaluation."""
    import importlib.util

    monkeypatch.setenv("MLFLOW_TRACKING_URI", f"file:{tmp_path / 'mlruns'}")
    spec = importlib.util.spec_from_file_location("train_lidar", Path(__file__).parents[1] / "scripts" / "train_lidar.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    # 100 steps are too few for BatchNorm running statistics at the config's momentum of 0.01
    # (an average over ~100 steps, fine for the 74k-step KITTI run): track them at 0.1 here
    cfg = yaml.safe_load((Path(__file__).parents[1] / "configs" / "kitti_pointpillars.yaml").read_text())
    cfg["model"]["norm_momentum"] = 0.1
    (tmp_path / "cfg.yaml").write_text(yaml.safe_dump(cfg))
    mod.main(["--config", str(tmp_path / "cfg.yaml"), "--fixture", "--overfit", "2", "--epochs", "100",
              "--eval-every", "0", "--workers", "0", "--device", "cpu", "--checkpoint-dir", str(tmp_path / "ckpt")])
    rec = json.loads((tmp_path / "ckpt" / "last_eval.json").read_text())
    assert rec["mAP3d_mod_R40"] > 90, rec["mAP3d_mod_R40"]
    assert (tmp_path / "ckpt" / "last.pth").exists() and (tmp_path / "ckpt" / "pointpillars.pth").exists()


def test_fusion_loss_pos_weight_scales_only_that_class_positives():
    from perceptnet.training import fusion_loss

    logits = torch.tensor([[0.3, -0.2, -1.0], [0.5, 0.1, 0.2]])
    fused = {"cls_logits": logits, "box_refine": torch.zeros(2, 7)}
    t = {"cls_target": torch.tensor([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]]),   # a cyclist, a background proposal
         "cls_weight": torch.ones(2), "reg_mask": torch.zeros(2, dtype=torch.bool), "reg_target": torch.zeros(2, 7)}
    base = fusion_loss(fused, t)["cls_loss"]
    weighted = fusion_loss(fused, t, pos_weight=[1.0, 1.0, 4.0])["cls_loss"]
    pos_term = torch.nn.functional.softplus(-logits[0, 2])                 # BCE of the cyclist positive
    assert torch.allclose(weighted - base, 3.0 * pos_term / 2)             # mean over the 2 proposals
    t["cls_target"][0, 2] = 0.0                                            # no positives: weights change nothing
    assert torch.allclose(fusion_loss(fused, t)["cls_loss"], fusion_loss(fused, t, pos_weight=[1, 1, 4.0])["cls_loss"])
