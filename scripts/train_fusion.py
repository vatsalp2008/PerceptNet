#!/usr/bin/env python
"""Train the ROI fusion head on top of the frozen LiDAR and camera branches.

    python scripts/train_fusion.py                       # needs a trained LiDAR checkpoint
    python scripts/train_fusion.py --resume auto
    python scripts/train_fusion.py --no-camera           # ablation: same head, LiDAR features only
    python scripts/train_fusion.py --smoke               # one step on the fixture (CPU)

Per frame: LiDAR proposals (frozen PointPillars, no grad) plus noisy copies of the GT
boxes -> camera FPN features ROIAligned over each projected box (frozen YOLO, no
grad; dropped with probability ``train.camera_dropout`` per ADR-006) -> fusion head
(trained) -> BCE re-scoring + box-refinement loss against 3D-IoU-matched GT.

Validation reports three rows on the val split, which is the experiment the
fusion module exists for:
    lidar_only            first-stage PointPillars output
    fusion                second stage with camera features
    fusion (no camera)    same head, image features zero-filled
The ``--no-camera`` ablation trains the second stage without images, separating
"a second stage helps" from "the camera helps".

``--camera-folds W0 W1 --fold-splits S0 S1`` cross-fits the camera features (A6): the camera ``Wk``
was fine-tuned on fold ``Sk`` (``scripts/make_folds.py``), and a training frame gets its ROI
features from the other fold's camera, one that never saw the image. Validation and the trained
model use ``--camera-weights``, the camera fine-tuned on every training frame, as at test time.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.augmentation import drop_points_random  # noqa: E402
from perceptnet.data.gt_sampling import points_in_boxes  # noqa: E402
from perceptnet.data.kitti_dataset import EpochSampler, KITTIDataset, frame_number, read_split  # noqa: E402
from perceptnet.evaluation.kitti_eval import format_kitti_results  # noqa: E402
from perceptnet.evaluation.runner import evaluate_model, moderate_map  # noqa: E402
from perceptnet.models.builder import (  # noqa: E402
    build_camera,
    build_fusion_head,
    build_lidar,
    probe_image_channels,
    state_dict_digest,
)
from perceptnet.models.perceptnet import PerceptNet, gather_bev_features  # noqa: E402
from perceptnet.training import (  # noqa: E402
    fusion_loss,
    file_sha256,
    fusion_targets,
    jitter_boxes,
    load_checkpoint,
    save_checkpoint,
)
from perceptnet.utils import apply_overrides, get_device, sample_rng, seed_everything  # noqa: E402

def fold_cameras(fold_ids, cameras, train_ids) -> dict:
    """Cross-fitting (A6): per training frame id, the camera of the *other* fold. ``fold_ids[k]``
    holds the frames camera ``cameras[k]`` was fine-tuned on; every training frame must lie in
    exactly one fold, so no frame meets the camera that memorized it."""
    if len(fold_ids) != 2 or len(cameras) != 2:
        raise ValueError("cross-fitting takes two folds and two cameras")
    a, b = set(fold_ids[0]), set(fold_ids[1])
    if a & b:
        raise ValueError(f"{len(a & b)} frames lie in both folds")
    missing = set(train_ids) - a - b
    if missing:
        raise ValueError(f"{len(missing)} training frames lie in neither fold, e.g. {sorted(missing)[:3]}")
    return {**{f: cameras[1] for f in a}, **{f: cameras[0] for f in b}}


FIXTURE = REPO / "tests" / "fixtures" / "mini_kitti"
FIXTURE_PC_RANGE = (0.0, -12.8, -3.0, 32.0, 12.8, 1.0)


def first(batch):
    return batch[0]


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the ROI fusion head")
    p.add_argument("--config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-config", default=None)
    p.add_argument("--lidar-checkpoint", default=None)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--no-camera", action="store_true", help="train the second stage on LiDAR features only")
    p.add_argument("--camera-folds", nargs=2, default=None, metavar=("W0", "W1"),
                   help="cross-fitting: cameras fine-tuned on --fold-splits S0 and S1")
    p.add_argument("--fold-splits", nargs=2, default=None, metavar=("S0", "S1"),
                   help="the folds the --camera-folds were fine-tuned on (perceptnet/data/splits)")
    p.add_argument("--pos-weight", type=float, nargs="+", default=None, metavar="W",
                   help="override train.pos_weight: BCE weight of each class's positives, in class order")
    p.add_argument("--point-dropout", type=float, nargs=2, default=None, metavar=("PROB", "MAX_RATE"),
                   help="override train.point_dropout_prob / point_dropout_max (ADR-006)")
    p.add_argument("--data-root", default=None)
    p.add_argument("--checkpoint-dir", default=None)
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--resume", default=None, help="path or 'auto'")
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--val-frames", type=int, default=None)
    p.add_argument("--max-frames", type=int, default=None, help="limit frames per epoch (timing)")
    p.add_argument("--time-budget-min", type=float, default=None,
                   help="stop cleanly before an epoch that would overrun this many minutes (resume later)")
    p.add_argument("--fixture", action="store_true")
    p.add_argument("--overfit", type=int, default=None)
    p.add_argument("--smoke", action="store_true")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE", help="fusion config overrides")
    p.add_argument("--set-lidar", nargs="*", default=[], metavar="KEY=VALUE",
                   help="LiDAR config overrides, e.g. dataset.train_split=train_core")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    fcfg = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    if args.pos_weight is not None:        # recorded in the run's config.yaml with everything else
        fcfg["train"]["pos_weight"] = list(args.pos_weight)
    if args.point_dropout is not None:
        fcfg["train"]["point_dropout_prob"], fcfg["train"]["point_dropout_max"] = args.point_dropout
    lidar_cfg_path = Path(args.lidar_config or REPO / fcfg.get("lidar_config", "configs/kitti_pointpillars.yaml"))
    lcfg = apply_overrides(yaml.safe_load(lidar_cfg_path.read_text()), args.set_lidar)
    tcfg, tgt = fcfg["train"], fcfg["targets"]
    device = get_device(args.device)
    fixture = args.fixture or args.smoke
    classes = tuple(lcfg["dataset"]["classes"])

    overrides = {"pc_range": FIXTURE_PC_RANGE} if fixture else {}
    lidar_ckpt = args.lidar_checkpoint or (None if args.smoke else fcfg["lidar_checkpoint"])
    lidar = build_lidar(lcfg, lidar_ckpt, device, **overrides)
    for p in lidar.parameters():
        p.requires_grad_(False)
    if lidar_ckpt is None:
        print("[warn] no LiDAR checkpoint: proposals come from an untrained branch (smoke only)")

    # --smoke stays offline unless camera weights are given explicitly
    no_camera = args.no_camera or (args.smoke and not args.camera_weights)
    camera = None if no_camera else build_camera(fcfg, device, args.camera_weights)
    image_channels = probe_image_channels(camera, fcfg["camera"]["fpn_level"]) if camera is not None else 1
    head = build_fusion_head(fcfg, lidar.backbone.out_channels, image_channels).to(device)
    model = PerceptNet.from_config(lidar, lcfg.get("postprocess"), fusion_head=head, camera_branch=camera,
                                   fpn_level=fcfg["camera"]["fpn_level"], fpn_stride=fcfg["camera"]["fpn_stride"],
                                   score_fusion=fcfg["fusion"].get("score_fusion", "geometric"))

    root = args.data_root or (str(FIXTURE) if fixture else lcfg["dataset"]["root"])
    if fixture:
        train_ids = val_ids = None
    else:
        train_ids, val_ids = read_split(lcfg["dataset"]["train_split"]), read_split(lcfg["dataset"]["val_split"])
    if args.overfit is not None:
        ids = train_ids or sorted(p.stem for p in (Path(root) / "training" / "velodyne").glob("*.bin"))
        train_ids = val_ids = ids[: args.overfit]
    fov = lcfg["dataset"].get("fov_only", True)
    train_set = KITTIDataset(root, "training", classes=classes, frame_ids=train_ids, fov_only=fov,
                             load_image=camera is not None)
    val_n = args.val_frames if args.val_frames is not None else tcfg.get("val_frames", 0)
    if val_ids and val_n and val_n < len(val_ids):
        val_ids = [val_ids[i] for i in np.linspace(0, len(val_ids) - 1, val_n).round().astype(int)]
    val_set = KITTIDataset(root, "training", classes=classes, frame_ids=val_ids, fov_only=fov,
                           load_image=camera is not None)
    camera_of = None
    if args.camera_folds:
        if camera is None or not args.fold_splits:
            raise SystemExit("--camera-folds needs the camera and --fold-splits")
        folds = [read_split(s) for s in args.fold_splits]
        camera_of = fold_cameras(folds, [build_camera(fcfg, device, w) for w in args.camera_folds], train_set.frame_ids)
        print(f"cross-fitted camera features: {len(folds[0])} + {len(folds[1])} frames, each from the other fold's "
              f"camera; validation with {Path(args.camera_weights or fcfg['camera']['weights']).name}", flush=True)
    workers = 0 if args.smoke else (args.workers if args.workers is not None else tcfg.get("num_workers", 4))
    # (epoch, index) keys: frame order and every per-frame draw depend only on the seed (ADR-009)
    loader = DataLoader(train_set, batch_size=1, sampler=EpochSampler(len(train_set), args.seed, not args.smoke),
                        num_workers=workers, collate_fn=first, persistent_workers=workers > 0)

    def frame_loss(sample, camera_on: bool, gen=None):
        with torch.no_grad():
            props = model.propose(sample["points"].to(device))
            gt = sample["boxes_3d"]
            if tgt.get("jitter_min_points", 0) > 0 and len(gt):
                # jittered copies only around objects the (possibly thinned) scan still shows (plan A3)
                inside = points_in_boxes(sample["points"].numpy()[:, :3], gt.numpy()).sum(0)
                gt = gt[torch.from_numpy(inside >= tgt["jitter_min_points"])]
            extra = jitter_boxes(gt.to(device), tgt.get("gt_jitter", 0), tgt.get("jitter_std", [0.25] * 7), gen)
            boxes = torch.cat([props["boxes"], extra], 0)
            feats = torch.cat([props["features"], gather_bev_features(props["bev_features"], extra, lidar.cfg)], 0)
            roi = valid = None
            if camera_on and len(boxes):
                started = None
                if camera_of is not None:          # the other fold's camera: it never saw this image
                    fmap = camera_of[sample["frame_id"]].features_from_tensor(sample["image"])[model.fpn_level]
                    started = {"fmap": fmap, "stream": None}
                roi, valid = model.image_features(sample["image"], sample["calib"], boxes, sample["image_shape"],
                                                  camera=started)
        if len(boxes) == 0:
            return None
        fused = head(feats, roi, camera_available=roi is not None, image_valid=valid)
        targets = fusion_targets(boxes, sample["boxes_3d"], sample["labels"], len(classes),
                                 tgt["fg_iou"], tgt["bg_iou"])
        return fusion_loss(fused, targets, tcfg.get("box_weight", 1.0), pos_weight=tcfg.get("pos_weight"))

    if args.smoke:
        print("[smoke] fusion-head training step on the mini-KITTI fixture")
        opt = torch.optim.AdamW(head.parameters(), lr=1e-3)
        head.train()
        losses = frame_loss(train_set[0], camera is not None)
        opt.zero_grad()
        losses["loss"].backward()
        opt.step()
        print(f"[smoke] loss={losses['loss'].item():.4f} (cls={losses['cls_loss'].item():.4f} "
              f"box={losses['box_loss'].item():.4f}); {int(losses['num_fg'])} foreground proposals")
        print("[smoke] OK - proposals -> ROI features -> fusion head -> loss -> backward -> step")
        return

    epochs = args.epochs or tcfg["epochs"]
    batch_frames = tcfg.get("batch_size", 8)
    frames_per_epoch = len(train_set) if args.max_frames is None else min(len(train_set), args.max_frames)
    steps_per_epoch = max(1, math.ceil(frames_per_epoch / batch_frames))
    optimizer = torch.optim.AdamW(head.parameters(), lr=args.lr or tcfg["lr"],
                                  weight_decay=tcfg.get("weight_decay", 0.01))
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs * steps_per_epoch)

    ckpt_dir = Path(args.checkpoint_dir or tcfg["checkpoint_dir"])
    if fixture and not args.checkpoint_dir:
        ckpt_dir = REPO / "outputs" / "fixture_fusion"
    if args.no_camera and not args.checkpoint_dir:
        ckpt_dir = ckpt_dir.with_name(ckpt_dir.name + "_no_camera")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.yaml").write_text(yaml.safe_dump(fcfg))
    # what the head was trained on, by name and hash (ADR-011): evaluation finds the same camera
    # weights wherever they are, and warns if the LiDAR weights differ. The *_path entries are
    # local hints only; scripts/prepare_release.py drops them.
    cam_weights = Path(args.camera_weights or fcfg["camera"]["weights"]) if camera is not None else None
    meta = {"image_channels": image_channels, "camera": camera is not None, "pos_weight": tcfg.get("pos_weight"),
            "camera_half": bool(camera is not None and camera.half),
            "camera_weights": cam_weights.name if cam_weights else None,
            "camera_weights_sha256": file_sha256(cam_weights) if cam_weights else None,
            "camera_weights_path": str(cam_weights.resolve()) if cam_weights and cam_weights.is_file() else None,
            "lidar_checkpoint": Path(lidar_ckpt).name if lidar_ckpt else None,
            "lidar_checkpoint_path": str(Path(lidar_ckpt).resolve()) if lidar_ckpt else None,
            "lidar_weights_digest": state_dict_digest(lidar.state_dict()) if lidar_ckpt else None}
    if args.camera_folds:                   # what the features were cross-fitted with, by name and hash
        meta["camera_folds"] = [{"weights": Path(w).name, "sha256": file_sha256(Path(w)), "split": s}
                                for w, s in zip(args.camera_folds, args.fold_splits)]
    metrics_path = ckpt_dir / "metrics.jsonl"

    start_epoch, step = 0, 0
    if args.resume:
        path = ckpt_dir / "last.pth" if args.resume == "auto" else Path(args.resume)
        if path.exists():
            ck = load_checkpoint(path, head, optimizer, scheduler, map_location=device)
            start_epoch, step = ck["epoch"], ck["step"]
            print(f"resumed from {path}: {start_epoch} epochs done")
        elif args.resume != "auto":
            raise FileNotFoundError(path)

    def log(rec):
        with metrics_path.open("a") as f:
            f.write(json.dumps(rec) + "\n")

    lidar_only_row = {}          # the LiDAR branch is frozen: its row is computed once per job

    def validate():
        head.eval()
        rows = {"lidar_only": lambda s: model.predict(s["points"].to(device), modality="lidar_only"),
                "fusion_no_camera": lambda s: model.predict(s["points"].to(device), modality="fusion")}
        if camera is not None:
            rows["fusion"] = lambda s: model.predict(s["points"].to(device), s["image"], s["calib"],
                                                     modality="fusion", image_shape=s["image_shape"])
        out = {}
        for name, fn in rows.items():
            if name == "lidar_only" and lidar_only_row:
                out[name] = lidar_only_row
                continue
            res, timing = evaluate_model(fn, val_set, classes,
                                         min_overlaps=lcfg.get("eval", {}).get("iou_thresholds"),
                                         interpolation="exact" if len(val_set) < 100 else "official",
                                         log_every=0, num_workers=min(4, workers))
            out[name] = {"results": res, "mAP3d_mod_R40": moderate_map(res, "3d"),
                         "mAPbev_mod_R40": moderate_map(res, "bev"), "ms_per_frame": timing["mean_ms"]}
            if name == "lidar_only":
                lidar_only_row.update(out[name])
            print(f"--- {name}  (3D mAP Mod R40 = {out[name]['mAP3d_mod_R40']:.2f}, "
                  f"{timing['mean_ms']:.0f} ms/frame)\n{format_kitti_results(res)}", flush=True)
        head.train()
        return out

    eval_every = args.eval_every if args.eval_every is not None else tcfg.get("eval_every", 5)
    log_every = tcfg.get("log_every", 200)
    dropout = tcfg.get("camera_dropout", 0.2)
    # random LiDAR point dropout (ADR-006): thinned scans keep camera and LiDAR aligned,
    # unlike flips or rotations, so the head can see degraded proposals during training
    pd_prob, pd_max = tcfg.get("point_dropout_prob", 0.0), tcfg.get("point_dropout_max", 0.0)
    print(f"training fusion head on {frames_per_epoch} frames/epoch ({batch_frames} frames/step), "
          f"camera={'on' if camera else 'off'} (dropout {dropout if camera else '-'}), "
          f"point dropout {pd_prob} x U(0, {pd_max}), epochs "
          f"{start_epoch + 1}..{epochs}, device {device}; validating on {len(val_set)} frames")

    head.train()
    t_job = time.time()
    epoch_times = []
    for epoch in range(start_epoch, epochs):
        if args.time_budget_min and epoch_times:
            needed = (max(epoch_times[-3:]) + (1800 if eval_every and (epoch + 1) % eval_every == 0 else 0)) / 60
            if (time.time() - t_job) / 60 + needed > args.time_budget_min:
                print(f"time budget: stopping before epoch {epoch + 1}; resume with --resume auto", flush=True)
                break
        t0 = time.time()
        optimizer.zero_grad(set_to_none=True)
        acc, n_acc, running = 0, 0, []
        loader.sampler.set_epoch(epoch)
        for i, sample in enumerate(loader):
            if i >= frames_per_epoch:
                break
            n = frame_number(sample["frame_id"])
            rng = sample_rng(args.seed, epoch, n, "fusion")
            gen = torch.Generator().manual_seed(int(sample_rng(args.seed, epoch, n, "jitter").integers(2 ** 62)))
            camera_on = camera is not None and rng.random() >= dropout
            if pd_prob > 0:
                sample["points"] = torch.from_numpy(drop_points_random(sample["points"].numpy(), rng, pd_prob, pd_max))
            losses = frame_loss(sample, camera_on, gen)
            if losses is None:
                continue
            if not math.isfinite(losses["loss"].item()):
                raise FloatingPointError(f"non-finite fusion loss at epoch {epoch} frame {i}")
            (losses["loss"] / batch_frames).backward()
            running.append({k: float(v.detach()) for k, v in losses.items()})
            acc += 1
            if acc == batch_frames or i == frames_per_epoch - 1:
                torch.nn.utils.clip_grad_norm_(head.parameters(), 10.0)
                optimizer.step()
                scheduler.step()
                optimizer.zero_grad(set_to_none=True)
                acc = 0
                step += 1
                n_acc += 1
                if step % max(1, log_every // batch_frames) == 0 or n_acc == 1:
                    mean = {k: float(np.mean([r[k] for r in running])) for k in running[0]}
                    running = []
                    rec = {"type": "train", "epoch": epoch + 1, "step": step, "lr": scheduler.get_last_lr()[0], **mean}
                    log(rec)
                    print(f"epoch {epoch + 1} step {step}: loss={mean['loss']:.4f} cls={mean['cls_loss']:.4f} "
                          f"box={mean['box_loss']:.4f} fg/frame={mean['num_fg']:.1f}", flush=True)
        save_checkpoint(ckpt_dir / "last.pth", head, optimizer, scheduler, None, epoch + 1, step, meta)
        save_checkpoint(ckpt_dir / "fusion_head.pth", head, epoch=epoch + 1, step=step, extra=meta)
        epoch_times.append(time.time() - t0)
        print(f"epoch {epoch + 1}/{epochs} done in {epoch_times[-1]:.0f}s", flush=True)
        if (eval_every and (epoch + 1) % eval_every == 0) or epoch + 1 == epochs:
            out = validate()
            log({"type": "eval", "epoch": epoch + 1, "step": step, "rows": out})
            (ckpt_dir / "last_eval.json").write_text(json.dumps(out, indent=2))
        if epoch + 1 == epochs:
            (ckpt_dir / "DONE").write_text(f"{epochs} epochs\n")


if __name__ == "__main__":
    main()
