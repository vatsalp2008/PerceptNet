"""Time the ROS node's per-scan work offline (``scripts/benchmark.py --node``).

A KITTI tracking drive is fed to :class:`~perceptnet.ros2.pipeline.ScanProcessor` the way
the bag replay feeds ``perceptnet_node``:

* full scans as PointCloud2-like payloads;
* rgb8 camera images in a stamp buffer, paired by time;
* LiDAR poses from OXTS as odometry for ego-motion;
* 100 ms between scans, processed one at a time, so the processor never waits for data.

What the offline numbers leave out is rclpy itself: building the object and marker messages
and the DDS transport. The ROS replay (``cluster/explorer/ros2_replay.sbatch``) measures
those. Each pass over the drive is one block. A pass whose median strays more than 20% from
the others is reported as stalled, because on shared GPU nodes time slicing can stretch a
whole block.
"""

from __future__ import annotations

import hashlib
import time
from collections import Counter
from types import SimpleNamespace
from typing import Optional

import cv2
import numpy as np

from perceptnet import profiling
from perceptnet.ros2.conversions import EgoMotion, StampBuffer, xyzi_to_pointcloud2_fields
from perceptnet.ros2.pipeline import NODE_GROUPS, STAGES, ScanProcessor

SCAN_PERIOD_NS = 100_000_000


def _stamp(ns: int):
    return SimpleNamespace(sec=ns // 1_000_000_000, nanosec=ns % 1_000_000_000)


def drive_messages(seq, frame: int, stamp_ns: int):
    """``(pose or None, image message or None, scan message or None)`` of one drive frame,
    like the KITTI player's (perceptnet/ros2/kitti_player.py): full scan, rgb8 image."""
    pose = seq.poses[frame] if seq.poses is not None and frame < len(seq.poses) else None
    image = None
    bgr = cv2.imread(str(seq.image_path(frame)))
    if bgr is not None:
        rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
        image = SimpleNamespace(encoding="rgb8", height=rgb.shape[0], width=rgb.shape[1], step=3 * rgb.shape[1],
                                data=rgb.tobytes(), header=SimpleNamespace(stamp=_stamp(stamp_ns), frame_id="camera"))
    scan = None
    points = seq.points(frame)
    if len(points):
        fields, step, data = xyzi_to_pointcloud2_fields(points)
        scan = SimpleNamespace(fields=fields, point_step=step, data=data, is_bigendian=False,
                               header=SimpleNamespace(stamp=_stamp(stamp_ns), frame_id="velodyne"))
    return pose, image, scan


def run_node_benchmark(model, seq, modality: str = "fusion", passes: int = 3, warmup: int = 20,
                       draw_debug: bool = True, conf: float = 0.1, sync_scans: int = 20,
                       max_frames: int = 0, engines=(), gpu_fov_crop: bool = True, tracker_backend=None,
                       tracker_configs=None, publisher_factory=None) -> dict:
    """Per-stage latency of the node's work on ``seq`` (:class:`KittiTrackingSequence` with
    ``fov_only=False``). ``tracker_configs``: per class, as the node's tracking profile (None: the
    spec's); ``publisher_factory``: makes the node's track publisher, fresh for every pass. Returns
    percentiles per stage, per node log group and in total."""
    frames = [f for f in seq.frames if seq.has_points(f)]
    if max_frames:
        frames = frames[:max_frames]
    rows, groups, model_host, model_gpu, totals, pass_of = [], [], [], [], [], []
    digest = hashlib.sha256()                    # every track of the first pass: equal outputs, equal digest
    stamp = 1_000_000_000

    def processor():
        proc = ScanProcessor(model, seq.calib, modality, conf=conf, images=StampBuffer(max_skew_ns=50_000_000),
                             ego=EgoMotion() if seq.poses is not None else None, sync_wait_s=0.0,
                             draw_debug=draw_debug, tracker_backend=tracker_backend, tracker_configs=tracker_configs,
                             publisher=publisher_factory() if publisher_factory else None)
        proc.gpu_fov_crop = gpu_fov_crop
        return proc

    for p in range(passes):
        proc = processor()                       # tracks start afresh on every pass over the drive
        for i, frame in enumerate(frames):
            stamp += SCAN_PERIOD_NS
            pose, image, scan = drive_messages(seq, frame, stamp)       # reading files is not timed
            if pose is not None:
                proc.ego.add(stamp, pose)
            if image is not None:
                proc.images.add(stamp, image)
                proc.image_shape = (image.height, image.width)
            t0 = time.perf_counter()
            res = proc.process_scan(scan)
            total = 1000.0 * (time.perf_counter() - t0)
            if p == 0 and res is not None:
                for t in sorted(res.tracks, key=lambda d: d["id"]):
                    digest.update(np.asarray([t["id"], t["label"], t["score"], *t["center"], *t["size"],
                                              t["orientation"]["z"], t["orientation"]["w"]], dtype=np.float64).tobytes())
            if res is None or (p == 0 and i < warmup):                  # the node warms up before scans
                continue
            rows.append(res.stages_ms)
            groups.append(dict(zip(NODE_GROUPS, res.node_stages_ms())))
            if res.model_ms:
                model_host.append(res.model_ms)
                model_gpu.append(res.model_gpu_ms)
            totals.append(total)
            pass_of.append(p)

    syncs = Counter()
    n_sync = 0
    proc = processor()
    for frame in frames[:sync_scans]:            # outside the timed passes: counting slows ops down
        stamp += SCAN_PERIOD_NS
        pose, image, scan = drive_messages(seq, frame, stamp)
        if pose is not None:
            proc.ego.add(stamp, pose)
        if image is not None:
            proc.images.add(stamp, image)
        with profiling.count_syncs() as counted:
            proc.process_scan(scan)
        syncs.update(counted["where"])
        n_sync += 1

    totals = np.asarray(totals)
    pass_medians = [float(np.median(totals[np.asarray(pass_of) == p])) for p in range(passes)
                    if (np.asarray(pass_of) == p).any()]
    typical = float(np.median(pass_medians)) if pass_medians else float("nan")
    return {
        "drive": seq.seq, "scans": len(frames), "passes": passes, "warmup": warmup, "modality": modality,
        "draw_debug": draw_debug, "timed_scans": len(totals),
        "total_ms": profiling.summarize({"total": t} for t in totals).get("total"),
        "stages_ms": {k: v for k, v in profiling.summarize(rows).items() if k in STAGES},
        "node_stages_ms": profiling.summarize(groups),
        "model_ms": profiling.summarize(model_host) if model_host else None,
        "model_gpu_ms": profiling.summarize(model_gpu) if model_gpu else None,
        "pass_median_ms": pass_medians,
        "stalled_passes": [p for p, m in enumerate(pass_medians) if abs(m - typical) > 0.2 * typical],
        "tracks_sha256": digest.hexdigest(),
        "syncs_per_scan": (sum(syncs.values()) / n_sync) if n_sync else None,
        "sync_sites": dict(syncs.most_common(20)),
        "environment": profiling.environment(engines),
    }


def format_node_table(result: dict) -> str:
    """Markdown: per-stage p50 / p99 / mean, then the totals."""
    lines = [f"Node work offline, drive {result['drive']} ({result['timed_scans']} scans, {result['modality']}, "
             f"debug image {'on' if result['draw_debug'] else 'off'})", "",
             "| Stage | p50 (ms) | p99 (ms) | mean (ms) |", "|---|---|---|---|"]
    for name in STAGES:
        s = result["stages_ms"].get(name)
        if s:
            lines.append(f"| {name} | {s['p50']:.2f} | {s['p99']:.2f} | {s['mean']:.2f} |")
    t = result["total_ms"]
    if t:
        lines.append(f"| **total** | **{t['p50']:.2f}** | **{t['p99']:.2f}** | **{t['mean']:.2f}** |")
    if result.get("syncs_per_scan") is not None:
        lines += ["", f"host-device synchronizations per scan: {result['syncs_per_scan']:.1f}"]
    if result["stalled_passes"]:
        lines.append(f"stalled passes (median off by > 20%): {result['stalled_passes']}")
    return "\n".join(lines)


def describe_model_stages(result: dict) -> Optional[str]:
    """Markdown table of the model's own stages (profiling on), host and GPU p50."""
    host, gpu = result.get("model_ms"), result.get("model_gpu_ms") or {}
    if not host:
        return None
    lines = ["| Model stage | host p50 (ms) | GPU p50 (ms) |", "|---|---|---|"]
    for name in sorted(host, key=lambda k: (k.split("/")[0], k.count("/"), k)):
        g = gpu.get(name, {}).get("p50")
        lines.append(f"| {name} | {host[name]['p50']:.2f} | {'' if g is None else f'{g:.2f}'} |")
    return "\n".join(lines)
