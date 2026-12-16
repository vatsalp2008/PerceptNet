#!/usr/bin/env python
"""Long stability run of the node's per-scan code: KITTI tracking drives back to back for hours.

    python scripts/soak.py --tracking-root data/kitti_tracking --seqs tune --hours 6 \\
        --lidar-checkpoint ... --fusion-checkpoint ... [--camera-weights ...] [--engines L C] \\
        --out outputs/soak/run.csv

One :class:`~perceptnet.ros2.pipeline.ScanProcessor` runs for the whole soak, as in the node,
with the ``tuned`` profile, its publishing rule and covariance scale, ego-motion from the OXTS
poses and each scan paired with its image. Drives play at the sensor's 10 Hz (``--rate``; 0:
as fast as possible) in a loop, each from the same start stamp, so time jumps back at every
drive boundary and tracking must restart cleanly.

Every minute a CSV row records the scans processed, their latency percentiles, the process's
resident memory, PyTorch's GPU memory, the live tracks inside the trackers, the publisher's
per-track entries, the highest track id so far and the tracking restarts. ``scripts/soak_report.py``
gives the verdict. A ``.done`` file next to the CSV marks a run that ended on time (no crash).
"""

from __future__ import annotations

import argparse
import csv
import json
import resource
import sys
import time
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

FIELDS = ("minute", "elapsed_s", "drives", "scans", "ms_p50", "ms_p90", "ms_p99", "ms_max", "rss_mb",
          "gpu_alloc_mb", "gpu_reserved_mb", "live_tracks", "publisher_entries", "max_track_id", "resets")


def rss_mb() -> float:
    """Resident memory now (Linux /proc), else the peak (getrusage)."""
    try:
        for line in Path("/proc/self/status").read_text().splitlines():
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024.0
    except OSError:
        pass
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return peak / (2 ** 20 if sys.platform == "darwin" else 1024.0)


def state_sizes(proc) -> tuple:
    """Live tracks inside the trackers, and the publisher's per-track entries."""
    live = sum(len(t.active_ids) for t in proc.trackers)
    pub = len(getattr(proc.publisher, "_count", {})) if proc.publisher is not None else 0
    return live, pub


def main(argv=None):
    import torch
    import yaml

    from perceptnet.data.kitti_tracking import TUNING_SEQS, KittiTrackingSequence
    from perceptnet.models.builder import build_perceptnet
    from perceptnet.optimization.node_benchmark import drive_messages
    from perceptnet.ros2.conversions import EgoMotion, StampBuffer
    from perceptnet.ros2.pipeline import CLASS_NAMES, ScanProcessor, make_publisher
    from perceptnet.tracking.tracker import load_covariance_scale, load_tracking_profile
    from perceptnet.utils import get_device, limit_cpu_threads

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--tracking-root", default=str(REPO / "data" / "kitti_tracking"))
    p.add_argument("--seqs", nargs="+", default=["tune"], help="sequence ids or 'tune' (never val: ADR-009)")
    p.add_argument("--hours", type=float, default=6.0)
    p.add_argument("--rate", type=float, default=10.0, help="scans per second (0: as fast as possible)")
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", required=True)
    p.add_argument("--fusion-checkpoint", required=True)
    p.add_argument("--camera-weights", default=None)
    p.add_argument("--engines", nargs=2, metavar=("LIDAR", "CAMERA"), default=None, help="TensorRT engines")
    p.add_argument("--profile", default="tuned")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--out", default=str(REPO / "outputs" / "soak" / "soak.csv"))
    args = p.parse_args(argv)
    seqs = [s for name in args.seqs for s in (TUNING_SEQS if name == "tune" else [name])]

    limit_cpu_threads()
    device = get_device()
    model = build_perceptnet(yaml.safe_load(Path(args.lidar_config).read_text()),
                             yaml.safe_load(Path(args.fusion_config).read_text()), args.lidar_checkpoint,
                             args.fusion_checkpoint, use_camera=True, camera_weights=args.camera_weights, device=device)
    if args.engines:
        from perceptnet.optimization.trt_runtime import attach_lidar_engine

        attach_lidar_engine(model, args.engines[0])
        model.camera.use_tensorrt(args.engines[1])
    configs = load_tracking_profile(args.tracking_config, args.profile, CLASS_NAMES)
    images, ego = StampBuffer(max_skew_ns=50_000_000), EgoMotion()
    drives = [KittiTrackingSequence(args.tracking_root, s, fov_only=False) for s in seqs]
    proc = ScanProcessor(model, drives[0].calib, "fusion", conf=0.1, images=images, ego=ego, sync_wait_s=0.0,
                         draw_debug=False, tracker_configs=configs,
                         publisher=make_publisher(args.tracking_config, args.profile, configs),
                         covariance_scale=load_covariance_scale(args.tracking_config, args.profile, CLASS_NAMES))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = out.with_suffix(".done")
    done.unlink(missing_ok=True)
    meta = {"seqs": seqs, "hours": args.hours, "rate": args.rate, "device": str(device),
            "gpu": torch.cuda.get_device_name() if device.type == "cuda" else None,
            "engines": bool(args.engines), "profile": args.profile}
    out.with_suffix(".json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"soak: {len(drives)} drives, {args.hours} h at {args.rate or 'max'} Hz on {meta['gpu'] or device}",
          flush=True)

    t_start = time.monotonic()
    end = t_start + 3600.0 * args.hours
    minute, window, played, max_id = 0, [], 0, -1
    next_row = t_start + 60.0
    period = 1.0 / args.rate if args.rate > 0 else 0.0
    with out.open("w", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(FIELDS)
        while time.monotonic() < end:
            seq = drives[played % len(drives)]
            proc.calib = seq.calib
            played += 1
            stamp, tick = 1_000_000_000, time.monotonic()
            for frame in seq.frames:
                if time.monotonic() >= end:
                    break
                stamp += 100_000_000
                pose, image, scan = drive_messages(seq, frame, stamp)
                if pose is not None:
                    ego.add(stamp, pose)
                if image is not None:
                    images.add(stamp, image)
                if scan is not None:
                    t0 = time.perf_counter()
                    res = proc.process_scan(scan)
                    window.append(1000.0 * (time.perf_counter() - t0))
                    if res is not None and res.tracks:
                        max_id = max(max_id, max(d["id"] for d in res.tracks))
                if period:
                    tick += period
                    time.sleep(max(0.0, tick - time.monotonic()))
                if time.monotonic() >= next_row:
                    minute += 1
                    ms = np.asarray(window) if window else np.zeros(1)
                    live, pub = state_sizes(proc)
                    gpu = (torch.cuda.memory_allocated() / 2**20, torch.cuda.memory_reserved() / 2**20) \
                        if device.type == "cuda" else (0.0, 0.0)
                    writer.writerow([minute, round(time.monotonic() - t_start, 1), played, len(window),
                                     *(round(float(np.percentile(ms, q)), 2) for q in (50, 90, 99)),
                                     round(float(ms.max()), 2), round(rss_mb(), 1), round(gpu[0], 1),
                                     round(gpu[1], 1), live, pub, max_id, proc.tracking_resets])
                    fh.flush()
                    if minute % 30 == 0:
                        print(f"{minute} min: {len(window)} scans, p99 {np.percentile(ms, 99):.1f} ms, "
                              f"RSS {rss_mb():.0f} MB, {live} live tracks, {proc.tracking_resets} restarts",
                              flush=True)
                    window, next_row = [], next_row + 60.0
    done.write_text(json.dumps({"drives_played": played, "resets": proc.tracking_resets, "max_track_id": max_id,
                                "minutes": minute}) + "\n")
    print(f"soak done: {minute} min, {played} drives, {proc.tracking_resets} restarts -> {out}", flush=True)


if __name__ == "__main__":
    main()
