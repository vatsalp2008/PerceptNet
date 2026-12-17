#!/usr/bin/env python
"""Train the PointPillars LiDAR branch on KITTI.

    python scripts/train_lidar.py                       # full run (train split, CUDA)
    python scripts/train_lidar.py --resume auto         # continue after a time-limit kill
    python scripts/train_lidar.py --smoke               # 1 step on the fixture (CPU OK)
    python scripts/train_lidar.py --fixture --overfit 2 --epochs 150   # can it learn?

Trains on the ``train`` split (3,712 frames) and validates on ``val`` (3,769) with the
official KITTI protocol every ``train.eval_every`` epochs. Anchor targets are assigned
inside the DataLoader workers (:class:`PointPillarsTargetCollator`), so the CPU-side
IoU matching overlaps with the GPU step.

Every epoch writes ``<checkpoint_dir>/last.pth`` (full state: model, optimizer,
one-cycle scheduler, AMP scaler, epoch) and ``pointpillars.pth`` (weights only, what
the fusion and evaluation scripts load). ``--resume auto`` picks up ``last.pth``.
Per-step losses and per-eval APs are appended to ``metrics.jsonl`` for plotting.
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

from perceptnet.data.gt_sampling import GTSampler  # noqa: E402
from perceptnet.data.kitti_dataset import EpochSampler, KITTIDataset, read_split, worker_init_fn  # noqa: E402
from perceptnet.data.painting import build_painter, painting_config  # noqa: E402
from perceptnet.data.road_plane import load_road_planes  # noqa: E402
from perceptnet.evaluation.kitti_eval import format_kitti_results  # noqa: E402
from perceptnet.evaluation.runner import evaluate_model, moderate_map  # noqa: E402
from perceptnet.models.losses import PointPillarsLoss  # noqa: E402
from perceptnet.models.perceptnet import PerceptNet  # noqa: E402
from perceptnet.training import (  # noqa: E402
    PointPillarsTargetCollator,
    build_assigner,
    build_lidar_model,
    build_pointpillars_config,
    file_sha256,
    lidar_training_step,
    model_type,
    refresh_batchnorm,
    load_checkpoint,
    restore_rng_state,
    rng_state,
    run_manifest,
    save_checkpoint,
)
from perceptnet.utils import apply_overrides, get_device, seed_everything  # noqa: E402

FIXTURE = REPO / "tests" / "fixtures" / "mini_kitti"
# Covers the fixture's objects (12-28 m ahead) on a small grid so CPU runs are quick.
FIXTURE_PC_RANGE = (0.0, -12.8, -3.0, 32.0, 12.8, 1.0)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Train the LiDAR detector (PointPillars or CenterPillar) on KITTI")
    p.add_argument("--config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--data-root", default=None, help="override dataset.root")
    p.add_argument("--checkpoint-dir", default=None, help="override train.checkpoint_dir")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--batch-size", type=int, default=None)
    p.add_argument("--workers", type=int, default=None)
    p.add_argument("--lr", type=float, default=None)
    p.add_argument("--amp", action="store_true", help="mixed precision (CUDA)")
    p.add_argument("--resume", default=None, help="checkpoint path, or 'auto' for <checkpoint_dir>/last.pth")
    p.add_argument("--eval-every", type=int, default=None)
    p.add_argument("--val-frames", type=int, default=None, help="evaluate on N evenly spaced val frames")
    p.add_argument("--max-steps", type=int, default=None, help="stop each epoch after N steps (timing)")
    p.add_argument("--time-budget-min", type=float, default=None,
                   help="stop cleanly (after saving) before an epoch that would overrun this many minutes; "
                        "rerun with --resume auto to continue. Writes DONE when all epochs finish.")
    p.add_argument("--no-augment", action="store_true")
    p.add_argument("--accumulate", type=int, default=None,
                   help="override train.accumulate: batches per optimizer step (gradient accumulation)")
    p.add_argument("--point-dropout", type=float, nargs=2, default=None, metavar=("PROB", "MAX_RATE"),
                   help="override augmentation.point_dropout_prob / point_dropout_max (ADR-006)")
    p.add_argument("--pc-range", type=float, nargs=6, default=None,
                   help="override model.pc_range (xmin ymin zmin xmax ymax zmax)")
    p.add_argument("--fixture", action="store_true", help="use the committed mini-KITTI fixture")
    p.add_argument("--overfit", type=int, default=None,
                   help="train AND evaluate on the first N training frames, no augmentation")
    p.add_argument("--smoke", action="store_true", help="1 step on the fixture (CPU OK)")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], metavar="KEY=VALUE",
                   help="config overrides, e.g. dataset.train_split=train_core (recorded in config.yaml)")
    p.add_argument("--device", default="auto")
    return p.parse_args(argv)


def evenly_spaced(ids, n):
    if not n or n >= len(ids):
        return list(ids)
    idx = np.linspace(0, len(ids) - 1, n).round().astype(int)
    return [ids[i] for i in idx]


def check_scene_overlap(train_name, val_name, train_scenes, val_scenes):
    """Refuse a val split that shares only some scenes with the train split (a mistake). One wholly
    inside it is a final run on the full train split, as on KITTI (dev is inside train): its scores
    show progress only. Returns whether the val split is held out."""
    shared = set(train_scenes) & set(val_scenes)
    if shared and shared != set(val_scenes):
        raise ValueError(f"{train_name} and {val_name} share {len(shared)} scenes")
    if shared:
        print(f"note: {val_name} is inside {train_name}: its scores show progress only, they are not held out")
    return not shared


def build_nuscenes_datasets(args, cfg_dict, pp_cfg):
    """The native nuScenes model's datasets (ADR-013): records of the configured infos files,
    filtered to the split's scenes."""
    from perceptnet.data.nuscenes_infos import read_scene_split
    from perceptnet.data.nuscenes_native import NuScenesNativeDataset, load_records

    ds = cfg_dict["dataset"]
    root = Path(args.data_root or ds["root"])
    records = [r for infos in ds["infos"] for r in load_records(root / infos)]
    train_scenes, val_scenes = set(read_scene_split(ds["train_split"])), set(read_scene_split(ds["val_split"]))
    check_scene_overlap(ds["train_split"], ds["val_split"], train_scenes, val_scenes)
    train_recs = [r for r in records if r["scene"] in train_scenes]
    val_recs = [r for r in records if r["scene"] in val_scenes]
    if args.overfit is not None:
        train_recs = val_recs = train_recs[: args.overfit]
    val_n = args.val_frames if args.val_frames is not None else cfg_dict["train"].get("val_frames", 0)
    val_recs = evenly_spaced(val_recs, val_n) if val_n else val_recs
    aug_cfg = dict(cfg_dict.get("augmentation") or {})
    gts = aug_cfg.pop("gt_sampling", None) or {}
    if gts.get("enabled"):
        raise NotImplementedError("GT sampling is not built for nuScenes yet (ADR-013): set "
                                  "augmentation.gt_sampling.enabled=false")
    for key in ("point_dropout_safe", "beam_sim"):
        if aug_cfg.pop(key, None):
            raise NotImplementedError(f"augmentation.{key} is KITTI-only")
    augment = cfg_dict["train"].get("augment", True) and not args.no_augment and args.overfit is None
    common = dict(classes=ds["classes"], max_sweeps=ds.get("max_sweeps", 10), pc_range=pp_cfg.pc_range,
                  min_points=ds.get("min_points", 1), ego_radius=ds.get("ego_radius", 1.0))
    train_set = NuScenesNativeDataset(root, train_recs, augment=augment, augment_cfg=aug_cfg, seed=args.seed, **common)
    val_set = NuScenesNativeDataset(root, val_recs, **common)
    print(f"nuScenes: train {len(train_set)} keyframes ({ds['train_split']}), validation {len(val_set)} "
          f"({ds['val_split']}), {common['max_sweeps']} sweeps", flush=True)
    return train_set, val_set


def is_nuscenes(cfg_dict) -> bool:
    return (cfg_dict.get("dataset") or {}).get("type") == "nuscenes"


def build_datasets(args, cfg_dict, pp_cfg):
    if is_nuscenes(cfg_dict):
        return build_nuscenes_datasets(args, cfg_dict, pp_cfg)
    ds = cfg_dict["dataset"]
    root = args.data_root or (str(FIXTURE) if args.fixture or args.smoke else ds["root"])
    classes = ds["classes"]
    fov = ds.get("fov_only", True)
    if args.fixture or args.smoke:
        train_ids = val_ids = None                  # both fixture frames
    else:
        train_ids, val_ids = read_split(ds["train_split"]), read_split(ds["val_split"])
    augment = cfg_dict["train"].get("augment", True) and not args.no_augment and args.overfit is None
    if args.overfit is not None:
        all_ids = train_ids or sorted(p.stem for p in (Path(root) / "training" / "velodyne").glob("*.bin"))
        train_ids = val_ids = all_ids[: args.overfit]

    aug_cfg = dict(cfg_dict.get("augmentation") or {})
    gts_cfg = aug_cfg.pop("gt_sampling", None) or {}
    # "PD-safe" point dropout (ADR-006): objects thinned below the database's minimum points stop
    # being targets and become ignore regions
    pd_safe = aug_cfg.pop("point_dropout_safe", False)
    # beam simulation (plan A5): training scans thinned to fewer laser rings, like a 32-beam sensor
    beam_sim = aug_cfg.pop("beam_sim", None)
    beam_sim = beam_sim if beam_sim and float(beam_sim.get("prob", 0)) > 0 else None
    ignore_thinned = dict(gts_cfg.get("min_points") or {c: 5 for c in classes}) if pd_safe else None
    sampler, road_planes = None, None
    if augment and gts_cfg.get("enabled", False) and not (args.fixture or args.smoke):
        info = Path(gts_cfg["db_info"])
        info = info if info.is_absolute() else Path(root) / info
        if not info.exists():
            raise FileNotFoundError(f"GT database {info} missing - run scripts/create_gt_database.py "
                                    f"(or set augmentation.gt_sampling.enabled: false)")
        sampler = GTSampler(info, classes, gts_cfg["sample_groups"], gts_cfg.get("min_points"),
                            gts_cfg.get("skip_difficulty", [-1]), seed=args.seed,
                            limit_whole_scene=gts_cfg.get("limit_whole_scene", True),
                            collision=gts_cfg.get("collision", "keep_first"),
                            use_road_plane=gts_cfg.get("use_road_plane", False), rings=beam_sim is not None)
        if gts_cfg.get("use_road_plane", False):
            planes_path = Path(gts_cfg.get("road_planes", "road_planes_lidar.npz"))
            planes_path = planes_path if planes_path.is_absolute() else Path(root) / planes_path
            if not planes_path.exists():
                raise FileNotFoundError(f"road planes {planes_path} missing - run scripts/estimate_road_planes.py")
            road_planes = load_road_planes(planes_path)
            print(f"road planes: {len(road_planes)} frames")
        print(f"GT sampling: {len(sampler)} database objects, targets {gts_cfg['sample_groups']}")
    # box painting (plan A8): training frames painted cross-fitted, validation by the test camera
    paint = painting_config(cfg_dict)
    train_painter = build_painter(cfg_dict, root, "train")
    val_painter = build_painter(cfg_dict, root, "eval")
    if paint is not None:
        print(f"box painting: train {paint.get('train_cache')}, validation {paint.get('eval_cache')}, "
              f"boxes from {paint.get('min_score', 0.1)}, paint dropout {paint.get('dropout', 0.0)}, "
              f"channels {list(train_painter.channel_names)}")
    train_set = KITTIDataset(root, "training", classes=classes, augment=augment, frame_ids=train_ids,
                             fov_only=fov, pc_range=pp_cfg.pc_range, load_image=False,
                             gt_sampler=sampler, augment_cfg=aug_cfg, seed=args.seed, road_planes=road_planes,
                             ignore_thinned=ignore_thinned, beam_sim=beam_sim, painter=train_painter,
                             paint_dropout=float((paint or {}).get("dropout", 0.0)))
    val_n = args.val_frames if args.val_frames is not None else cfg_dict["train"].get("val_frames", 0)
    val_set = KITTIDataset(root, "training", classes=classes, augment=False,
                           frame_ids=evenly_spaced(val_ids, val_n) if val_ids else None,
                           fov_only=fov, load_image=False, painter=val_painter)
    return train_set, val_set


def paint_caches(*datasets) -> dict:
    """Name and SHA-256 of each dataset's 2D detection cache (box painting), for the run manifest."""
    out = {}
    for name, ds in zip(("train", "val"), datasets):
        painter = getattr(ds, "painter", None)
        if painter is not None:
            out[name] = {"split": painter.cache.meta.get("split"), "frames": len(painter.cache),
                         "cameras": [{k: c.get(k) for k in ("weights", "sha256", "trained_on")}
                                     for c in painter.cache.meta.get("cameras", [])]}
    return out


def run_validation(model, val_set, cfg_dict, device, num_workers: int = 0):
    model.eval()
    wrapper = PerceptNet.from_config(model, cfg_dict.get("postprocess"))
    classes = tuple(cfg_dict["dataset"]["classes"])
    if is_nuscenes(cfg_dict):                   # nuScenes' metrics (ADR-013)
        from perceptnet.evaluation.nuscenes_runner import evaluate_native

        results, timing = evaluate_native(lambda s: wrapper.propose(s["points"].to(device)), val_set, classes,
                                          num_workers=num_workers, log_every=1000)
        model.train()
        return results, timing
    results, timing = evaluate_model(
        lambda s: wrapper.predict(s["points"].to(device), modality="lidar_only"),
        val_set, classes, min_overlaps=cfg_dict.get("eval", {}).get("iou_thresholds"),
        interpolation="exact" if len(val_set) < 100 else "official", log_every=1000,
        num_workers=num_workers,
    )
    model.train()
    return results, timing


def main(argv=None):
    args = parse_args(argv)
    seed_everything(args.seed)
    cfg_dict = apply_overrides(yaml.safe_load(Path(args.config).read_text()), args.set)
    if args.point_dropout is not None:     # recorded in the run's config.yaml with everything else
        aug = cfg_dict.setdefault("augmentation", {})
        aug["point_dropout_prob"], aug["point_dropout_max"] = args.point_dropout
    if args.accumulate is not None:
        cfg_dict["train"]["accumulate"] = args.accumulate
    tcfg = cfg_dict["train"]
    device = get_device(args.device)

    overrides = {"pc_range": FIXTURE_PC_RANGE} if (args.fixture or args.smoke) else {}
    if args.pc_range:
        overrides["pc_range"] = tuple(args.pc_range)
    pp_cfg = build_pointpillars_config(cfg_dict["model"], **overrides)
    train_set, val_set = build_datasets(args, cfg_dict, pp_cfg)

    batch_size = args.batch_size or tcfg["batch_size"]
    if args.smoke or args.fixture:
        batch_size = min(batch_size, len(train_set))
    workers = 0 if args.smoke else (args.workers if args.workers is not None else tcfg.get("num_workers", 4))
    center = model_type(cfg_dict["model"]) == "centerpillar"
    if center:                              # CenterPillar (plan A2): heatmap targets, its own loss
        from perceptnet.models.center_losses import CenterPillarLoss, center_training_step
        from perceptnet.models.center_targets import CenterTargetCollator

        collator = CenterTargetCollator(pp_cfg)
    else:
        collator = PointPillarsTargetCollator(pp_cfg, build_assigner(cfg_dict.get("assigner"), pp_cfg))
    # (epoch, index) keys: the data each epoch sees depends only on the seed (ADR-009)
    loader = DataLoader(
        train_set, batch_size=batch_size, sampler=EpochSampler(len(train_set), args.seed, shuffle=not args.smoke),
        num_workers=workers,
        collate_fn=collator, drop_last=len(train_set) > batch_size, pin_memory=device.type == "cuda",
        persistent_workers=workers > 0, worker_init_fn=worker_init_fn,
    )

    model = build_lidar_model(cfg_dict["model"], **overrides).to(device)
    if center:
        loss_fn = CenterPillarLoss(pp_cfg, **cfg_dict.get("loss", {})).to(device)
        training_step = center_training_step
    else:
        loss_fn = PointPillarsLoss(num_classes=pp_cfg.num_classes, **cfg_dict.get("loss", {}))
        training_step = lidar_training_step
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True

    if args.smoke:
        print("[smoke] one LiDAR training step on the mini-KITTI fixture")
        opt = torch.optim.AdamW(model.parameters(), lr=1e-3)
        batch = next(iter(loader))
        losses = training_step(model, batch, loss_fn, device)
        opt.zero_grad()
        losses["loss"].backward()
        opt.step()
        parts = " ".join(f"{k.replace('_loss', '')}={v.item():.4f}" for k, v in losses.items() if k != "loss")
        if center:
            what = f"{int(sum(batch[k].sum() for k in batch if k.startswith('mask_')))} object centers"
        else:
            what = f"{int((batch['cls_targets'] >= 0).sum())} positive anchors"
        print(f"[smoke] loss={losses['loss'].item():.4f} ({parts}); {what}")
        print("[smoke] OK - data -> targets -> forward -> loss -> backward -> step")
        return

    epochs = args.epochs or tcfg["epochs"]
    lr = args.lr or tcfg["lr"]
    steps_per_epoch = len(loader) if args.max_steps is None else min(len(loader), args.max_steps)
    # Gradient accumulation: one optimizer step per `accum` batches. With batch 4 and accum 8 the
    # optimizer sees OpenPCDet's 8 GPUs x 4 frames per step, while BatchNorm still normalizes over
    # 4 frames at a time, as it does on each of those GPUs (no synced BN).
    accum = max(1, int(tcfg.get("accumulate", 1)))
    opt_steps_per_epoch = math.ceil(steps_per_epoch / accum)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=tcfg.get("weight_decay", 0.01),
                                  betas=(0.95, 0.99))
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, max_lr=lr, total_steps=epochs * opt_steps_per_epoch, pct_start=tcfg.get("pct_start", 0.4),
        div_factor=tcfg.get("div_factor", 10), base_momentum=0.85, max_momentum=0.95,
    )
    amp = (args.amp or tcfg.get("amp", False)) and device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=amp)

    ckpt_dir = Path(args.checkpoint_dir or tcfg["checkpoint_dir"])
    if args.fixture and not args.checkpoint_dir:
        ckpt_dir = REPO / "outputs" / "fixture_overfit"
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    (ckpt_dir / "config.yaml").write_text(yaml.safe_dump(cfg_dict))
    gts = (cfg_dict.get("augmentation") or {}).get("gt_sampling") or {}
    db_info = Path(gts["db_info"]) if gts.get("enabled") and gts.get("db_info") else None
    if db_info is not None and not db_info.is_absolute():
        db_info = Path(train_set.root.parent) / db_info
    manifest = run_manifest(REPO, cfg_dict, args.seed,
                            {"train": cfg_dict["dataset"]["train_split"], "val": cfg_dict["dataset"]["val_split"]},
                            extra={"gt_database_sha256": file_sha256(db_info) if db_info else None,
                                   "train_frames": len(train_set), "val_frames": len(val_set),
                                   "paint_caches": paint_caches(train_set, val_set)})
    (ckpt_dir / "run.json").write_text(json.dumps(manifest, indent=2) + "\n")
    metrics_path = ckpt_dir / "metrics.jsonl"

    start_epoch, step = 0, 0
    if args.resume:
        path = ckpt_dir / "last.pth" if args.resume == "auto" else Path(args.resume)
        if path.exists():
            ckpt = load_checkpoint(path, model, optimizer, scheduler, scaler, map_location=device)
            start_epoch, step = ckpt["epoch"], ckpt["step"]
            restore_rng_state(ckpt.get("extra", {}).get("rng"))
            print(f"resumed from {path}: {start_epoch} epochs done, step {step}")
        elif args.resume != "auto":
            raise FileNotFoundError(path)
        else:
            print(f"no checkpoint at {path}; starting fresh")

    mlflow = None
    try:
        import mlflow as _mlflow

        _mlflow.set_experiment(tcfg.get("mlflow_experiment", "perceptnet-lidar"))
        _mlflow.start_run(run_name=ckpt_dir.name)
        _mlflow.log_params({"lr": lr, "epochs": epochs, "batch_size": batch_size, "amp": amp,
                            "train_frames": len(train_set), "val_frames": len(val_set)})
        mlflow = _mlflow
    except Exception as exc:  # mlflow is optional
        print(f"[info] mlflow disabled ({exc.__class__.__name__})")

    def log(record):
        with metrics_path.open("a") as f:
            f.write(json.dumps(record) + "\n")

    eval_every = args.eval_every if args.eval_every is not None else tcfg.get("eval_every", 10)
    log_every = tcfg.get("log_every", 50)
    print(f"training on {len(train_set)} frames ({opt_steps_per_epoch} optimizer steps/epoch, batch {batch_size}"
          f"{f' x {accum} accumulated' if accum > 1 else ''}) "
          f"for epochs {start_epoch + 1}..{epochs} on {device}{' with AMP' if amp else ''}; "
          f"validating on {len(val_set)} frames")

    model.train()
    t_job = time.time()
    epoch_times = []
    for epoch in range(start_epoch, epochs):
        if args.time_budget_min and epoch_times:
            needed = (max(epoch_times[-3:]) + (600 if eval_every and (epoch + 1) % eval_every == 0 else 0)) / 60
            if (time.time() - t_job) / 60 + needed > args.time_budget_min:
                print(f"time budget: stopping before epoch {epoch + 1} ({epoch} of {epochs} done); "
                      f"resume with --resume auto", flush=True)
                break
        t_epoch = time.time()
        t_last = time.time()
        window = {}                                          # losses of the batches since the last optimizer step
        optimizer.zero_grad(set_to_none=True)
        loader.sampler.set_epoch(epoch)
        for i, batch in enumerate(loader):
            if i >= steps_per_epoch:
                break
            with torch.autocast(device_type=device.type, enabled=amp):
                losses = training_step(model, batch, loss_fn, device)
            loss = losses["loss"]
            if not math.isfinite(loss.item()):
                raise FloatingPointError(f"non-finite loss at epoch {epoch} step {i}: {loss.item()}")
            scaler.scale(loss / accum).backward()
            for k, v in losses.items():                      # mean over the accumulated batches, for the log
                window[k] = window.get(k, 0.0) + float(v.detach()) / accum
            if (i + 1) % accum and i + 1 < steps_per_epoch:
                continue
            scaler.unscale_(optimizer)
            grad_norm = torch.nn.utils.clip_grad_norm_(model.parameters(), tcfg.get("grad_clip", 10.0))
            scaler.step(optimizer)
            scaler.update()
            scheduler.step()
            optimizer.zero_grad(set_to_none=True)
            step += 1
            first = i + 1 <= accum
            means, window = window, {}
            if step % log_every == 0 or first:
                rec = {"type": "train", "epoch": epoch + 1, "step": step,
                       "lr": scheduler.get_last_lr()[0], "grad_norm": float(grad_norm), **means,
                       "s_per_step": (time.time() - t_last) / (1 if first else log_every)}
                t_last = time.time()
                log(rec)
                # the loss terms are the model's own (anchor head: cls / box / dir; CenterPillar:
                # heatmap / reg / iou)
                terms = " ".join(f"{k.replace('_loss', '')}={means[k]:.4f}" for k in means if k != "loss")
                print(f"epoch {epoch + 1} step {step}: loss={rec['loss']:.4f} {terms} lr={rec['lr']:.2e} "
                      f"{rec['s_per_step']:.3f}s/step", flush=True)
                if mlflow:
                    mlflow.log_metrics({k: rec[k] for k in ("lr", *means)}, step=step)

        save_checkpoint(ckpt_dir / "last.pth", model, optimizer, scheduler, scaler, epoch + 1, step,
                        extra={"run": manifest, "rng": rng_state()})
        torch.save(model.state_dict(), ckpt_dir / "pointpillars.pth")
        epoch_times.append(time.time() - t_epoch)
        # peak training memory, so a run's needs are known before it lands on a smaller GPU
        peak = (f"; peak GPU memory {torch.cuda.max_memory_allocated(device) / 2**30:.1f} GiB"
                if device.type == "cuda" else "")
        print(f"epoch {epoch + 1}/{epochs} done in {epoch_times[-1]:.0f}s{peak}; saved {ckpt_dir / 'last.pth'}",
              flush=True)

        last = epoch + 1 == epochs
        if (eval_every and (epoch + 1) % eval_every == 0) or last:
            if args.overfit is not None:              # running statistics of a short run (refresh_batchnorm)
                refresh_batchnorm(model, [val_set[i]["points"].to(device) for i in range(len(val_set))])
            results, timing = run_validation(model, val_set, cfg_dict, device,
                                             num_workers=min(4, loader.num_workers))
            if is_nuscenes(cfg_dict):
                from perceptnet.evaluation.nuscenes_runner import format_native_results

                print(format_native_results(results))
                rec = {"type": "eval", "epoch": epoch + 1, "step": step, "results": results,
                       "mAP": results["summary"]["mAP"], "NDS": results["summary"].get("NDS"),
                       "ms_per_frame": timing["mean_ms"]}
                log(rec)
                print(f"validation NDS = {rec['NDS']:.2f}, mAP = {rec['mAP']:.2f}; {timing['mean_ms']:.0f} ms/frame",
                      flush=True)
                if mlflow:
                    mlflow.log_metrics({"val_NDS": rec["NDS"], "val_mAP": rec["mAP"]}, step=step)
                (ckpt_dir / "last_eval.json").write_text(json.dumps(rec, indent=2, default=float))
                if last:
                    (ckpt_dir / "DONE").write_text(f"{epochs} epochs\n")
                continue
            print(format_kitti_results(results))
            rec = {"type": "eval", "epoch": epoch + 1, "step": step, "results": results,
                   "mAP3d_mod_R40": moderate_map(results, "3d"), "mAPbev_mod_R40": moderate_map(results, "bev"),
                   "ms_per_frame": timing["mean_ms"]}
            log(rec)
            print(f"val mAP (3D, Moderate, R40) = {rec['mAP3d_mod_R40']:.2f}  "
                  f"(BEV {rec['mAPbev_mod_R40']:.2f}); {timing['mean_ms']:.0f} ms/frame", flush=True)
            if mlflow:
                mlflow.log_metrics({"val_mAP3d_mod": rec["mAP3d_mod_R40"],
                                    "val_mAPbev_mod": rec["mAPbev_mod_R40"]}, step=step)
            (ckpt_dir / "last_eval.json").write_text(json.dumps(rec, indent=2))
        if last:
            (ckpt_dir / "DONE").write_text(f"{epochs} epochs\n")

    if mlflow:
        mlflow.end_run()


if __name__ == "__main__":
    main()
