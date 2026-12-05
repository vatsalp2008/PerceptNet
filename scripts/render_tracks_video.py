#!/usr/bin/env python
"""Render a KITTI tracking drive with PerceptNet's tracks as video frames (and an MP4 / GIF).

    python scripts/render_tracks_video.py --root data/kitti_tracking --seq 0001 \
        --results outputs/tracking/fusion/data --summary outputs/tracking/fusion.json \
        --out outputs/videos/tracks_0001.mp4 --gif outputs/videos/tracks_0001.gif

Left: the camera image with every track's 3D box projected into it, coloured by track id
and labelled with it. Right: a bird's-eye view of the LiDAR scan with the same boxes and
each track's recent path (its world positions from the OXTS poses, drawn in the current
LiDAR frame), so an identity switch shows as a change of colour. Only the tracks the MOT
metrics count are drawn: ``--summary`` (the JSON ``scripts/track.py`` wrote) keeps tracks
at or above each class's best-MOTA threshold, ``--min-frames`` drops short ones
(``scripts/plot_tracks.py`` applies the same rules).

Frames are written as PNGs to ``--frames-dir``; ``--out`` encodes them with ffmpeg as an
H.264 MP4, and ``--gif`` / ``--webp`` encode a clip of them (``--gif-frames`` START COUNT at
``--gif-width`` px) as a palette GIF or an animated WebP. Both play inline in a GitHub README;
the WebP is about a quarter of the GIF's size (it needs an ffmpeg built with libwebp).
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.calibration import boxes_camera_to_lidar  # noqa: E402
from perceptnet.data.kitti_tracking import KittiTrackingSequence  # noqa: E402
from perceptnet.visualization.image_viz import draw_projected_boxes_3d  # noqa: E402

sys.path.insert(0, str(REPO / "scripts"))
from plot_tracks import load_results, summary_thresholds  # noqa: E402

# 20 well-separated colours (matplotlib tab20, BGR), cycled by track id
_PALETTE = [(180, 119, 31), (232, 199, 174), (14, 127, 255), (120, 187, 255), (44, 160, 44), (138, 223, 152),
            (40, 39, 214), (150, 152, 255), (189, 103, 148), (213, 176, 197), (75, 86, 140), (148, 156, 196),
            (194, 119, 227), (210, 182, 247), (127, 127, 127), (199, 199, 199), (34, 189, 188), (141, 219, 219),
            (207, 190, 23), (229, 218, 158)]
CLASS_SHORT = {"car": "car", "pedestrian": "ped", "cyclist": "cyc"}
ID_STRIDE = 100000          # scripts/track.py offsets each class's track ids by this; labels show the id within the class


def track_color(tid: int):
    return _PALETTE[(tid * 7) % len(_PALETTE)]          # spread consecutive ids over the palette


def bev_corners(boxes_lidar: np.ndarray) -> np.ndarray:
    """``(N, 4, 2)`` BEV corners (x, y) of LiDAR-frame boxes ``[x, y, z, dx, dy, dz, yaw]``."""
    x, y, dx, dy, yaw = boxes_lidar[:, 0], boxes_lidar[:, 1], boxes_lidar[:, 3], boxes_lidar[:, 4], boxes_lidar[:, 6]
    local = np.array([[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]])
    c, s = np.cos(yaw)[:, None], np.sin(yaw)[:, None]
    lx, ly = local[None, :, 0] * dx[:, None], local[None, :, 1] * dy[:, None]
    return np.stack([x[:, None] + lx * c - ly * s, y[:, None] + lx * s + ly * c], axis=-1)


class BevCanvas:
    """Bird's-eye view: x forward (up), y left (left), ``scale`` px per metre."""

    def __init__(self, height: int, x_range=(-5.0, 60.0), y_half: float = 30.0):
        self.h = height
        self.s = height / (x_range[1] - x_range[0])
        self.w = int(round(2 * y_half * self.s))
        self.x0, self.y_half = x_range[0], y_half

    def to_px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        u = self.w / 2 - xy[:, 1] * self.s
        v = self.h - (xy[:, 0] - self.x0) * self.s
        return np.stack([u, v], axis=1)

    def blank(self) -> np.ndarray:
        import cv2

        img = np.full((self.h, self.w, 3), 18, np.uint8)
        for r in range(10, int(self.h / self.s) + 10, 10):    # range rings every 10 m
            cv2.circle(img, tuple(self.to_px([[0.0, 0.0]])[0].astype(int)), int(r * self.s), (45, 45, 45), 1,
                       cv2.LINE_AA)
        return img


def render_frame(seq, frame, tracks_at, trails, canvas, image_height: int):
    import cv2

    img = cv2.imread(str(seq.image_path(frame)))
    if img is None:
        return None
    boxes = sorted(tracks_at.get(frame, []), key=lambda t: float(np.hypot(t[2][0], t[2][1])))   # nearest first
    placed = []                                                  # label rectangles already drawn
    for tid, cls, b in boxes:
        img = draw_projected_boxes_3d(img, b[None], seq.calib, color=track_color(tid), thickness=2)
        top_uv, top_d = seq.calib.velo_to_image(np.c_[bev_corners(b[None])[0], np.full(4, b[2] + b[5] / 2)])
        bot_uv, bot_d = seq.calib.velo_to_image(np.c_[bev_corners(b[None])[0], np.full(4, b[2] - b[5] / 2)])
        if not (np.all(top_d > 1e-3) and np.all(bot_d > 1e-3)) or bot_uv[:, 1].max() - top_uv[:, 1].min() < 25:
            continue                                             # behind the camera, or too far to label
        label = f"{CLASS_SHORT.get(cls, cls)} {tid % ID_STRIDE}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 1)
        x, y = int(top_uv[:, 0].mean()) - tw // 2, int(top_uv[:, 1].min()) - 6
        # objects cut by the image border keep their label in view
        x, y = min(max(x, 2), img.shape[1] - tw - 2), min(max(y, th + 2), img.shape[0] - 4)
        rect = (x - 2, y - th - 2, x + tw + 2, y + 3)
        if any(not (rect[2] < r[0] or rect[0] > r[2] or rect[3] < r[1] or rect[1] > r[3]) for r in placed):
            continue                                             # would cover a nearer object's label
        placed.append(rect)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3, cv2.LINE_AA)
        cv2.putText(img, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, 0.55, track_color(tid), 1, cv2.LINE_AA)
    scale = image_height / img.shape[0]
    img = cv2.resize(img, (int(round(img.shape[1] * scale)), image_height), interpolation=cv2.INTER_AREA)

    bev = canvas.blank()
    if seq.has_points(frame):
        pts = seq.points(frame)
        keep = (pts[:, 0] > canvas.x0) & (np.abs(pts[:, 1]) < canvas.y_half) & (pts[:, 2] > -2.5)
        px = canvas.to_px(pts[keep, :2]).astype(int)
        inside = (px[:, 0] >= 0) & (px[:, 0] < canvas.w) & (px[:, 1] >= 0) & (px[:, 1] < canvas.h)
        px = px[inside]
        bev[px[:, 1], px[:, 0]] = (150, 150, 150)
    T_inv = np.linalg.inv(seq.poses[frame]) if seq.poses is not None else None
    for tid, cls, b in boxes:
        color = track_color(tid)
        if T_inv is not None and len(trails[tid]) > 1:            # recent path, in this frame's LiDAR frame
            hist = [p for f, p in trails[tid] if frame - 20 <= f <= frame]
            if len(hist) > 1:
                w = np.c_[np.array(hist), np.ones(len(hist))] @ T_inv.T
                cv2.polylines(bev, [canvas.to_px(w[:, :2]).astype(np.int32)], False, color, 1, cv2.LINE_AA)
        poly = canvas.to_px(bev_corners(b[None])[0]).astype(np.int32)
        cv2.polylines(bev, [poly], True, color, 2, cv2.LINE_AA)
    cv2.fillPoly(bev, [canvas.to_px([[0.0, 0.8], [0.0, -0.8], [-4.0, -0.8], [-4.0, 0.8]]).astype(np.int32)],
                 (255, 255, 255))                                     # the ego car at the origin
    frame_img = np.concatenate([img, bev], axis=1)
    title = f"KITTI tracking {seq.seq}  frame {frame:04d}"
    (tw, th), _ = cv2.getTextSize(title, cv2.FONT_HERSHEY_SIMPLEX, 0.6, 1)
    cv2.rectangle(frame_img, (4, 4), (16 + tw, 14 + th), (0, 0, 0), -1)
    cv2.putText(frame_img, title, (10, 9 + th), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)
    return frame_img


def encode(frames_dir: Path, out: Path, fps: float, gif: Path = None, gif_frames=None, gif_width: int = 960,
           webp: Path = None):
    ffmpeg = shutil.which("ffmpeg")
    if ffmpeg is None:
        print(f"ffmpeg not found: frames are in {frames_dir}")
        return
    pattern = str(frames_dir / "%06d.png")
    if out:
        out.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-i", pattern,
                        "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p",
                        "-crf", "22", "-movflags", "+faststart", str(out)], check=True)
        print(f"wrote {out}")
    start, count = gif_frames or (0, 80)
    if webp:
        webp.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(start),
                        "-i", pattern, "-frames:v", str(count), "-vf", f"scale={gif_width}:-1:flags=lanczos",
                        "-c:v", "libwebp_anim", "-lossless", "0", "-quality", "55", "-compression_level", "6",
                        "-loop", "0", str(webp)], check=True)
        print(f"wrote {webp}")
    if gif:
        gif.parent.mkdir(parents=True, exist_ok=True)
        filt = (f"fps={fps},scale={gif_width}:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=128[p];"
                f"[b][p]paletteuse=dither=bayer:bayer_scale=4")
        subprocess.run([ffmpeg, "-y", "-loglevel", "error", "-framerate", str(fps), "-start_number", str(start),
                        "-i", pattern, "-frames:v", str(count), "-vf", filt, str(gif)], check=True)
        print(f"wrote {gif}")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/kitti_tracking")
    p.add_argument("--seq", default="0001")
    p.add_argument("--results", required=True, help="directory with <seq>.txt tracker output")
    p.add_argument("--summary", default=None, help="scripts/track.py JSON: keep tracks above the best-MOTA thresholds")
    p.add_argument("--classes", nargs="+", default=["car", "pedestrian", "cyclist"])
    p.add_argument("--min-frames", type=int, default=3)
    p.add_argument("--first", type=int, default=0, help="first frame to render")
    p.add_argument("--count", type=int, default=0, help="frames to render (0: to the end)")
    p.add_argument("--height", type=int, default=375, help="output height in px")
    p.add_argument("--frames-dir", default=None, help="where the PNG frames go (default: a temp dir)")
    p.add_argument("--out", default=None, help="MP4 to encode (needs ffmpeg)")
    p.add_argument("--gif", default=None, help="GIF clip to encode (needs ffmpeg)")
    p.add_argument("--webp", default=None, help="animated WebP clip to encode (needs ffmpeg with libwebp)")
    p.add_argument("--gif-frames", type=int, nargs=2, default=None, metavar=("START", "COUNT"),
                   help="the clip's frames (default 0 80)")
    p.add_argument("--gif-width", type=int, default=960, help="the clip's width in px")
    p.add_argument("--fps", type=float, default=10.0)
    args = p.parse_args(argv)
    import cv2

    seq = KittiTrackingSequence(args.root, args.seq)
    classes = {c.lower() for c in args.classes}
    thresholds = summary_thresholds(args.summary) if args.summary else None
    results = load_results(Path(args.results) / f"{seq.seq}.txt", classes, thresholds, args.min_frames)
    types = {}
    for line in (Path(args.results) / f"{seq.seq}.txt").read_text().splitlines():
        q = line.split()
        if len(q) > 2:
            types[int(q[1])] = q[2].lower()
    tracks_at, trails = defaultdict(list), defaultdict(list)
    for tid, rows in results.items():
        boxes = boxes_camera_to_lidar(np.stack([b for _, b in rows]), seq.calib)
        for (f, _), b in zip(rows, boxes):
            tracks_at[f].append((tid, types.get(tid, "car"), b))
            if seq.poses is not None:
                trails[tid].append((f, (seq.poses[f] @ np.r_[b[:3], 1.0])[:3]))      # world xyz

    frames = [f for f in seq.frames if f >= args.first]
    frames = frames[: args.count] if args.count else frames
    canvas = BevCanvas(args.height)
    tmp = None
    frames_dir = Path(args.frames_dir) if args.frames_dir else Path(tmp := tempfile.mkdtemp(prefix="pn_frames_"))
    frames_dir.mkdir(parents=True, exist_ok=True)
    n = 0
    for f in frames:
        img = render_frame(seq, f, tracks_at, trails, canvas, args.height)
        if img is None:
            continue
        cv2.imwrite(str(frames_dir / f"{n:06d}.png"), img)
        n += 1
    print(f"rendered {n} frames of sequence {seq.seq} ({len(results)} tracks) to {frames_dir}")
    if args.out or args.gif or args.webp:
        encode(frames_dir, Path(args.out) if args.out else None, args.fps, Path(args.gif) if args.gif else None,
               args.gif_frames, args.gif_width, Path(args.webp) if args.webp else None)
        if tmp:
            shutil.rmtree(tmp)


if __name__ == "__main__":
    main()
