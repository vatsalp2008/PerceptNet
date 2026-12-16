#!/usr/bin/env python
"""Export a KITTI tracking drive as data for the web viewer in ``site/viewer/``.

    python scripts/export_web_scene.py --root data/kitti_tracking --seq 0015 \\
        --det-cache outputs/tracking/runs/det_fusion_v12b_val --out site/data/0015 \\
        --check-results outputs/tracking/runs/fusion_v12b_tuned/data

The tracks are the ROS node's: the per-class trackers of a ``configs/tracking.yaml`` profile,
fed the cached detections a ``scripts/track.py --det-cache`` run wrote, with ego-motion
compensation and the profile's live publishing rule (``perceptnet/ros2/pipeline.py``
``ScanProcessor._track``). Three track sets are written:

* ``live``: what the node publishes (the publishing rule applied frame by frame);
* ``all``: every track the trackers report, before the publishing rule;
* ``no_ego``: the same trackers without ego-motion compensation, then the publishing rule.

``--extra-set NAME=DIR`` adds a set from another detection cache, such as a
``scripts/whatif_detections.py`` scenario, tracked and published like ``live``.

``--check-results`` compares ``all`` with a ``scripts/track.py --save-dir`` output of the same
detections. They should be the same tracks, frame by frame.

Output (``--out``):

* ``scene.json``: per frame the track sets, the ground truth (Car, Pedestrian, Cyclist) and the
  raw detections; the LiDAR poses (LiDAR -> world, from OXTS), the ego speed, the camera
  calibration and the layout of the binary files.
* ``points/NNN.bin``: the full 360° scans, ``chunk`` frames per file, downsampled. The layout is
  ``uint32 n``, ``uint32 count[n]``, then every frame's ``int16 xyz`` (``point_scale`` m per
  unit, LiDAR frame), then every frame's ``uint8`` attribute (intensity 0-127, +128 when the point
  is in the camera's view).
* ``map.bin``: the whole drive's scans stitched in the world frame, with tracked and labeled
  objects cut out, voxel-downsampled. ``uint32 count``, then ``int16 xyz`` (``map.scale``), then
  ``uint8`` height above the road under the nearest point of the car's path (``map.height_scale``
  m per unit), which colors the map when the road climbs or falls.
* ``images/NNNNNN.jpg``: the left color camera, resized.

KITTI is licensed CC BY-NC-SA 3.0. The exported data is derived from it, so the same license
applies: attribution, non-commercial use, share-alike.
"""

from __future__ import annotations

import argparse
import itertools
import json
import struct
import sys
from pathlib import Path
from typing import Callable, Dict, List, Optional, Sequence

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))
sys.path.insert(0, str(REPO / "scripts"))

from perceptnet.data.calibration import boxes_camera_to_lidar  # noqa: E402
from perceptnet.data.gt_sampling import points_in_boxes  # noqa: E402
from perceptnet.data.kitti_tracking import KittiTrackingSequence, load_oxts  # noqa: E402
from perceptnet.tracking.tracker import Tracker, load_tracking_profile  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")
FPS = 10.0
OXTS_VF = 8                                # OXTS column: forward velocity (m/s)
MAP_HEIGHT_SCALE = 0.02                    # map.bin's height above the road: m per unit
# what the viewer shows for scripts/whatif_detections.py's scenarios: the share of the scan the
# detector did not see, and whether the camera or the LiDAR was off
SCENARIO_META = {
    "lidar_drop_50": {"drop": 0.5, "text": "Half of each scan's points removed before detection."},
    "lidar_drop_90": {"drop": 0.9, "text": "90% of each scan's points removed before detection."},
    "camera_off": {"camera_off": True, "text": "No image: the second stage zero-fills its image features, and "
                                               "pedestrians need a higher score to be published."},
    "lidar_off": {"drop": 1.0, "text": "No scan: the camera-only fallback (2D boxes lifted to 3D)."},
}
EMPTY = {"boxes": np.zeros((0, 7)), "scores": np.zeros(0), "names": np.zeros(0, dtype=object)}


# --------------------------------------------------------------------------- #
# Tracks, as the node computes them
# --------------------------------------------------------------------------- #
def replay_tracks(seq: KittiTrackingSequence, detect: Callable, tracker_configs: Dict, publisher=None,
                  ego_motion: bool = True, classes: Sequence[str] = CLASSES, camera: bool = True) -> tuple:
    """Run the node's trackers over ``seq``. Returns ``(reported, published)``: per frame a list
    of :class:`~perceptnet.tracking.tracker.TrackState`, before and after ``publisher``.

    Mirrors ``ScanProcessor._track``: one tracker per class with a shared id counter, each fed
    its class's detections with the label of its class, then the publisher over all classes
    (``camera``: whether the detections had the camera image, which picks the publisher's rules)."""
    ids = itertools.count()
    trackers = [Tracker(config=tracker_configs[c], id_source=ids) for c in classes]
    reported, published, prev = [], [], None
    for frame in seq.frames:
        det = detect(seq, frame) if seq.has_points(frame) else EMPTY
        T = seq.ego_motion(prev, frame) if (ego_motion and prev is not None) else None
        tracks = []
        for k, c in enumerate(classes):
            m = np.asarray(det["names"]) == c
            tracks += trackers[k].update(np.asarray(det["boxes"])[m], np.asarray(det["scores"])[m],
                                         np.full(int(m.sum()), k, dtype=np.int64), ego_transform=T)
        reported.append(list(tracks))
        published.append(publisher(list(tracks), camera=camera) if publisher is not None else list(tracks))
        prev = frame
    return reported, published


def track_rows(tracks: List, fps: float = FPS) -> list:
    """Compact JSON rows ``[id, class, x, y, z, dx, dy, dz, yaw, vx, vy, score, coasting]``: LiDAR
    frame, speed in m/s, and the frames since the track last had a detection (0: seen this frame;
    more: its box is the Kalman filter's prediction)."""
    rows = []
    for t in tracks:
        b = np.asarray(t.box, dtype=float)
        v = np.asarray(t.velocity, dtype=float) * fps
        rows.append([int(t.id), int(t.label), *np.round(b[:6], 2).tolist(), round(float(b[6]), 3),
                     round(float(v[0]), 2), round(float(v[1]), 2), round(float(t.score), 3),
                     int(getattr(t, "time_since_update", 0))])
    return rows


def compare_with_results(reported: List[List], results_txt: Path, seq: KittiTrackingSequence,
                         classes: Sequence[str] = CLASSES) -> dict:
    """Compare per-frame tracks with a ``scripts/track.py --save-dir`` file (KITTI tracking format,
    camera-frame boxes): per frame and class, the same number of tracks with the same centers."""
    ref: Dict[tuple, list] = {}
    for line in results_txt.read_text().splitlines():
        p = line.split()
        if len(p) < 17:
            continue
        h, w, l, x, y, z, ry = (float(v) for v in p[10:17])
        ref.setdefault((int(p[0]), p[2].lower()), []).append([x, y, z, l, w, h, ry])
    count_mismatch, max_err = 0, 0.0
    for fi, frame in enumerate(seq.frames):
        for k, c in enumerate(classes):
            mine = np.array([np.asarray(t.box)[:3] for t in reported[fi] if int(t.label) == k]).reshape(-1, 3)
            theirs = ref.get((frame, c.lower()), [])
            theirs = boxes_camera_to_lidar(np.array(theirs), seq.calib)[:, :3] if theirs else np.zeros((0, 3))
            if len(mine) != len(theirs):
                count_mismatch += 1
                continue
            if len(mine):
                d = np.linalg.norm(mine[:, None] - theirs[None], axis=-1)
                max_err = max(max_err, float(d.min(axis=1).max()))
    return {"frames_with_count_mismatch": count_mismatch, "max_center_error_m": round(max_err, 4)}


# --------------------------------------------------------------------------- #
# Points
# --------------------------------------------------------------------------- #
def voxel_downsample(points: np.ndarray, voxel: float) -> np.ndarray:
    """Indices of one point per ``voxel``-sized cell (the first in input order), in input order."""
    if len(points) == 0:
        return np.zeros(0, dtype=np.int64)
    keys = np.floor(np.asarray(points)[:, :3] / voxel).astype(np.int64)
    _, first = np.unique(keys, axis=0, return_index=True)
    return np.sort(first)


def select_points(points: np.ndarray, keep_always: np.ndarray, voxel: float, max_points: int,
                  seed: int) -> np.ndarray:
    """Indices of the points to export: every point in ``keep_always`` (those on objects), plus a
    voxel-downsampled, then randomly capped, share of the rest. Deterministic for a ``seed``."""
    always = np.flatnonzero(keep_always)
    rest = np.flatnonzero(~keep_always)
    rest = rest[voxel_downsample(points[rest], voxel)]
    room = max(max_points - len(always), 0)
    if len(rest) > room:
        rest = np.sort(np.random.default_rng(seed).choice(rest, room, replace=False))
    return np.sort(np.concatenate([always, rest]))


def quantize(xyz: np.ndarray, scale: float) -> np.ndarray:
    q = np.round(np.asarray(xyz, dtype=np.float64) / scale)
    if np.abs(q).max(initial=0) > 32767:
        raise ValueError(f"coordinates exceed int16 at {scale} m per unit")
    return q.astype("<i2")


def pack_chunk(frames: List[tuple], scale: float) -> bytes:
    """``frames``: per frame ``(xyz (N, 3) float, attr (N,) uint8)``; see the module docstring."""
    head = struct.pack("<I", len(frames)) + struct.pack(f"<{len(frames)}I", *[len(a) for _, a in frames])
    xyz = b"".join(quantize(p, scale).tobytes() for p, _ in frames)
    attr = b"".join(np.asarray(a, dtype=np.uint8).tobytes() for _, a in frames)
    return head + xyz + attr


def unpack_chunk(data: bytes, scale: float) -> List[tuple]:
    """Inverse of :func:`pack_chunk` (the viewer reads the same layout)."""
    n = struct.unpack_from("<I", data, 0)[0]
    counts = struct.unpack_from(f"<{n}I", data, 4)
    off = 4 + 4 * n
    total = int(sum(counts))
    xyz = np.frombuffer(data, dtype="<i2", count=3 * total, offset=off).reshape(-1, 3).astype(np.float64) * scale
    attr = np.frombuffer(data, dtype=np.uint8, count=total, offset=off + 6 * total)
    out, start = [], 0
    for c in counts:
        out.append((xyz[start:start + c], attr[start:start + c]))
        start += c
    return out


def point_attr(intensity: np.ndarray, in_view: np.ndarray) -> np.ndarray:
    """Intensity (0-1) as 0-127, +128 for points the camera sees."""
    return (np.clip(np.asarray(intensity) * 127.0, 0, 127).astype(np.uint8) | (np.asarray(in_view, bool) * 128)
            ).astype(np.uint8)


def height_above_road(world: np.ndarray, path: np.ndarray, lidar_height: float = 1.73,
                      batch: int = 65536) -> np.ndarray:
    """Height of each world point above the road under the car's nearest path point (in XY):
    the LiDAR's world z there minus its mounting height."""
    out = np.empty(len(world))
    for s in range(0, len(world), batch):
        d = ((world[s:s + batch, None, :2] - path[None, :, :2]) ** 2).sum(-1)
        out[s:s + batch] = world[s:s + batch, 2] - (path[d.argmin(1), 2] - lidar_height)
    return out


def grow(boxes: np.ndarray, margin: float) -> np.ndarray:
    b = np.asarray(boxes, dtype=np.float64).reshape(-1, 7).copy()
    b[:, 3:6] += 2 * margin
    return b


def object_mask(points: np.ndarray, boxes: np.ndarray, margin: float) -> np.ndarray:
    """Points inside any of ``boxes`` grown by ``margin`` (checked near each box only)."""
    mask = np.zeros(len(points), dtype=bool)
    boxes = grow(boxes, margin)
    for b in boxes:
        r = 0.5 * float(np.linalg.norm(b[3:5])) + 0.1
        near = np.flatnonzero(np.abs(points[:, 0] - b[0]) < r)
        near = near[np.abs(points[near, 1] - b[1]) < r]
        if len(near):
            mask[near[points_in_boxes(points[near, :3], b[None])[:, 0]]] = True
    return mask


# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
def export_scene(root: Path, seq_id: str, detect: Callable, tracker_configs: Dict, make_publisher: Callable,
                 out: Path, first: int = 0, count: int = 0, max_points: int = 22000, voxel: float = 0.1,
                 view_range: float = 55.0, map_voxel: float = 0.15, map_range: float = 35.0, map_every: int = 2,
                 image_width: int = 760, chunk: int = 10, point_scale: float = 0.01, title: str = "",
                 model_label: str = "", check_results: Optional[Path] = None,
                 extra_sets: Optional[Dict[str, Callable]] = None, extra_meta: Optional[Dict[str, dict]] = None) -> dict:
    import cv2

    seq = KittiTrackingSequence(root, seq_id)                     # what the model sees: camera view
    full = KittiTrackingSequence(root, seq_id, fov_only=False)    # what the viewer shows: 360°
    if seq.poses is None:
        raise SystemExit("the viewer needs OXTS poses (oxts/<seq>.txt and Tr_imu_velo in the calib)")

    reported, live = replay_tracks(seq, detect, tracker_configs, make_publisher())
    _, no_ego = replay_tracks(seq, detect, tracker_configs, make_publisher(), ego_motion=False)
    # a set without the camera is published by the camera-off rules, as the node does
    extra = {name: replay_tracks(seq, fn, tracker_configs, make_publisher(),
                                 camera=not (extra_meta or {}).get(name, {}).get("camera_off", False))[1]
             for name, fn in (extra_sets or {}).items()}
    check = compare_with_results(reported, check_results, seq) if check_results else None

    frames = [f for f in seq.frames if f >= first]
    frames = frames[:count] if count else frames
    shape = seq.image_shape()
    oxts = load_oxts(root / "training" / "oxts" / f"{seq.seq}.txt")
    out.mkdir(parents=True, exist_ok=True)
    (out / "points").mkdir(exist_ok=True)
    (out / "images").mkdir(exist_ok=True)

    origin = seq.poses[frames[0]][:3, 3].copy()                   # world coordinates relative to it
    rows, chunk_files, pending, map_parts = [], [], [], []
    img_w = img_h = 0
    for i, f in enumerate(frames):
        gt = seq.gt(f, CLASSES)
        det = detect(seq, f) if seq.has_points(f) else EMPTY
        cls_index = {c: k for k, c in enumerate(CLASSES)}
        rows.append({
            "live": track_rows(live[f]),
            "all": track_rows(reported[f]),
            "no_ego": track_rows(no_ego[f]),
            **{name: track_rows(pub[f]) for name, pub in extra.items()},
            "gt": [[int(t), cls_index[str(n)], *np.round(b[:6], 2).tolist(), round(float(b[6]), 3)]
                   for t, n, b in zip(gt["ids"], gt["names"], gt["boxes"])],
            "det": [[cls_index[str(n)], *np.round(b[:6], 2).tolist(), round(float(b[6]), 3), round(float(s), 3)]
                    for n, b, s in zip(det["names"], np.asarray(det["boxes"]).reshape(-1, 7), det["scores"])],
        })

        pts = full.points(f)
        if len(pts):
            near = (np.hypot(pts[:, 0], pts[:, 1]) < view_range) & (pts[:, 2] > -3.0) & (pts[:, 2] < 4.0)
            pts = pts[near]
        objects = np.concatenate([np.asarray([t.box for t in reported[f]]).reshape(-1, 7),
                                  np.asarray(gt["boxes"]).reshape(-1, 7)])
        on_object = object_mask(pts, objects, 0.2)
        keep = select_points(pts, on_object, voxel, max_points, seed=int(f))
        _, _, in_view = seq.calib.project_lidar_to_image(pts[keep, :3], shape)
        pending.append((pts[keep, :3], point_attr(pts[keep, 3], in_view)))
        if len(pending) == chunk or i == len(frames) - 1:
            name = f"points/{len(chunk_files):03d}.bin"
            (out / name).write_bytes(pack_chunk(pending, point_scale))
            chunk_files.append(name)
            pending = []

        if i % map_every == 0 and len(pts):                       # the street, without its objects
            ann = seq.annotations(f)["boxes"]
            ann = ann[~np.isnan(ann).any(axis=1)]
            cut = object_mask(pts, np.concatenate([objects, ann]), 0.3)
            static = pts[(~cut) & (np.hypot(pts[:, 0], pts[:, 1]) < map_range)]
            world = (np.c_[static[:, :3], np.ones(len(static))] @ seq.poses[f].T)[:, :3] - origin
            map_parts.append(world)

        img = cv2.imread(str(seq.image_path(f)))
        if img is not None:
            s = image_width / img.shape[1]
            img = cv2.resize(img, (image_width, int(round(img.shape[0] * s))), interpolation=cv2.INTER_AREA)
            img_h, img_w = img.shape[:2]
            ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 74])
            (out / "images" / f"{i:06d}.jpg").write_bytes(buf.tobytes())

    world = np.concatenate(map_parts) if map_parts else np.zeros((0, 3))
    world = world[voxel_downsample(world, map_voxel)]
    map_scale = max(0.01, float(np.ceil(np.abs(world).max(initial=0) / 32000.0 * 100.0)) / 100.0)
    path = np.array([seq.poses[f][:3, 3] - origin for f in frames])
    heights = np.clip(np.round(height_above_road(world, path) / MAP_HEIGHT_SCALE), 0, 255).astype(np.uint8)
    (out / "map.bin").write_bytes(struct.pack("<I", len(world)) + quantize(world, map_scale).tobytes()
                                  + heights.tobytes())

    poses = []
    for f in frames:
        P = seq.poses[f].copy()
        P[:3, 3] -= origin
        poses.append(np.round(P.reshape(-1), 5).tolist())
    calib = seq.calib
    scene = {
        "format": 1,
        "title": title or f"KITTI tracking drive {seq.seq}",
        "sequence": seq.seq,
        "model": model_label,
        "attribution": ("Data: the KITTI Vision Benchmark Suite (A. Geiger, P. Lenz, R. Urtasun, CVPR 2012), "
                        "licensed CC BY-NC-SA 3.0. This export is derived from it under the same license."),
        "fps": FPS,
        "n_frames": len(frames),
        "frame_ids": frames,
        "classes": list(CLASSES),
        "track_sets": {
            "live": {"text": "What the ROS node publishes: each track once its running mean score reaches its "
                             "class's threshold."},
            "all": {"text": "Every track the trackers report, before the publishing rule."},
            "no_ego": {"text": "The same trackers without ego-motion compensation (speeds relative to the car)."},
            **{name: dict((extra_meta or {}).get(name, {})) for name in extra},
        },
        "point_scale": point_scale,
        "chunk_frames": chunk,
        "chunks": chunk_files,
        "map": {"file": "map.bin", "scale": map_scale, "points": int(len(world)), "voxel": map_voxel,
                "height_scale": MAP_HEIGHT_SCALE},
        "image": {"dir": "images", "width": img_w, "height": img_h, "ext": "jpg"},
        "calib": {"P2": np.round(calib.P2.reshape(-1), 6).tolist(), "R0": np.round(calib.R0.reshape(-1), 8).tolist(),
                  "V2C": np.round(calib.V2C.reshape(-1), 8).tolist(), "image_scale": img_w / shape[1] if img_w else 1.0,
                  "source_size": [int(shape[1]), int(shape[0])]},
        "poses": poses,
        "ego_speed": [round(float(oxts[f, OXTS_VF]), 2) if f < len(oxts) else 0.0 for f in frames],
        "frames": rows,
    }
    (out / "scene.json").write_text(json.dumps(scene, separators=(",", ":")))
    sizes = {"scene.json": (out / "scene.json").stat().st_size,
             "points": sum((out / c).stat().st_size for c in chunk_files),
             "map.bin": (out / "map.bin").stat().st_size,
             "images": sum(p.stat().st_size for p in (out / "images").glob("*.jpg"))}
    return {"frames": len(frames), "map_points": int(len(world)), "bytes": sizes, "check": check}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/kitti_tracking")
    p.add_argument("--seq", default="0015")
    p.add_argument("--det-cache", required=True, help="directory of scripts/track.py cached detections (<seq>.npz)")
    p.add_argument("--tracking-config", default=str(REPO / "configs" / "tracking.yaml"))
    p.add_argument("--profile", default="tuned")
    p.add_argument("--out", required=True)
    p.add_argument("--first", type=int, default=0)
    p.add_argument("--count", type=int, default=0, help="frames to export (0: to the end)")
    p.add_argument("--max-points", type=int, default=22000, help="points per scan")
    p.add_argument("--voxel", type=float, default=0.1, help="scan downsampling cell (m)")
    p.add_argument("--map-voxel", type=float, default=0.15, help="map downsampling cell (m)")
    p.add_argument("--image-width", type=int, default=760)
    p.add_argument("--title", default="")
    p.add_argument("--model-label", default="PerceptNet v1.2.0, tuned tracker, live publishing")
    p.add_argument("--check-results", default=None,
                   help="directory of scripts/track.py --save-dir output for the same detections")
    p.add_argument("--extra-set", nargs="*", default=[], metavar="NAME=DIR",
                   help="more track sets from other detection caches (e.g. scripts/whatif_detections.py output)")
    args = p.parse_args(argv)

    from track import cached_detections
    from perceptnet.ros2.pipeline import make_publisher

    seq = KittiTrackingSequence(args.root, args.seq)
    detect = cached_detections(Path(args.det_cache) / f"{seq.seq}.npz", seq, None, CLASSES)
    configs = load_tracking_profile(args.tracking_config, args.profile, CLASSES)
    extra, meta = {}, {}
    for item in args.extra_set:
        name, _, directory = item.partition("=")
        extra[name] = cached_detections(Path(directory) / f"{seq.seq}.npz", seq, None, CLASSES)
        meta[name] = SCENARIO_META.get(name, {})
    report = export_scene(
        Path(args.root), args.seq, detect, configs, lambda: make_publisher(args.tracking_config, args.profile, configs),
        Path(args.out), first=args.first, count=args.count, max_points=args.max_points, voxel=args.voxel,
        map_voxel=args.map_voxel, image_width=args.image_width, title=args.title, model_label=args.model_label,
        check_results=Path(args.check_results) / f"{seq.seq}.txt" if args.check_results else None,
        extra_sets=extra, extra_meta=meta)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
