#!/usr/bin/env python
"""Pictures of each step PerceptNet takes on one frame, for the explainer video and the project page.

    python scripts/explain_frame.py --root data/kitti_tracking --seq 0015 --frame 120 \\
        --lidar-checkpoint ... --fusion-checkpoint ... --camera-weights ... --out outputs/explainer/stages

Writes, in the viewer's colors (Car blue, Pedestrian pink, Cyclist amber):

* ``photo.jpg``: the camera image;
* ``photo_yolo.png``: YOLO's 2D boxes on it (what the camera finds);
* ``bev_points.png``: the LiDAR scan from above, colored by height (forward is up);
* ``bev_pillars.png``: the 0.16 m pillars PointPillars groups the points into;
* ``bev_heat.png``: the anchor head's per-class scores, where the network thinks objects are;
* ``bev_boxes.png``: the fused 3D detections from above;
* ``photo_3d.png``: the same 3D boxes projected into the image;
* ``stages.json``: counts for the captions.

The detections are the fusion model's published ones (score >= ``--min-score``), before
tracking. This draws pictures and scores nothing.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_tracking import KittiTrackingSequence  # noqa: E402

BG = (23, 15, 11)                                           # #0b0f17 as BGR
CLASS_BGR = [(255, 163, 77), (138, 92, 255), (77, 192, 255)]  # #4da3ff, #ff5c8a, #ffc04d
CLASS_NAMES = ["Car", "Pedestrian", "Cyclist"]
RAMP = np.array([[0.16, 0.24, 0.38], [0.30, 0.58, 0.84], [0.90, 0.95, 1.0]])   # RGB, the viewer's height ramp


def ramp(t: np.ndarray) -> np.ndarray:
    """``(N,)`` in [0, 1] -> ``(N, 3)`` BGR uint8 along the viewer's ramp."""
    t = np.clip(np.asarray(t, dtype=np.float64), 0, 1)[:, None]
    lo = RAMP[0] + (RAMP[1] - RAMP[0]) * np.clip(t * 2, 0, 1)
    hi = RAMP[1] + (RAMP[2] - RAMP[1]) * np.clip(t * 2 - 1, 0, 1)
    rgb = np.where(t < 0.5, lo, hi)
    return (rgb[:, ::-1] * 255).round().astype(np.uint8)


class Bev:
    """Bird's-eye canvas over the LiDAR range: forward (x) up, left (y) left, ``s`` px per metre.
    :meth:`crop` cuts the saved pictures to ``view`` (x_max, half width), around the car."""

    def __init__(self, pc_range, s: float = 20.0, view=(45.0, 22.5)):
        self.x0, self.y0, _, self.x1, self.y1, _ = pc_range
        self.s = s
        self.h, self.w = int(round((self.x1 - self.x0) * s)), int(round((self.y1 - self.y0) * s))
        self.view = view

    def crop(self, img: np.ndarray) -> np.ndarray:
        (u0, v0), (u1, v1) = self.px([[self.view[0], self.view[1]], [-2.0, -self.view[1]]]).astype(int)
        return img[max(v0, 0):v1, max(u0, 0):u1]

    def px(self, xy: np.ndarray) -> np.ndarray:
        xy = np.asarray(xy, dtype=np.float64).reshape(-1, 2)
        return np.stack([(self.y1 - xy[:, 1]) * self.s, (self.x1 - xy[:, 0]) * self.s], axis=1)

    def blank(self) -> np.ndarray:
        import cv2

        img = np.zeros((self.h, self.w, 3), np.uint8)
        img[:] = BG
        o = self.px([[0.0, 0.0]])[0]
        for r in range(10, 80, 10):                          # range rings every 10 m
            cv2.circle(img, (int(o[0]), int(o[1])), int(r * self.s), (52, 44, 38), 1, cv2.LINE_AA)
        return img

    def points(self, img: np.ndarray, pts: np.ndarray, colors: np.ndarray, radius: int = 1) -> None:
        import cv2

        p = self.px(pts[:, :2]).astype(int)
        ok = (p[:, 0] >= 0) & (p[:, 0] < self.w) & (p[:, 1] >= 0) & (p[:, 1] < self.h)
        if radius <= 1:
            img[p[ok, 1], p[ok, 0]] = colors[ok]
        else:
            for (u, v), c in zip(p[ok], colors[ok]):
                cv2.circle(img, (int(u), int(v)), radius, tuple(int(x) for x in c), -1)

    def box(self, img, b, color, thickness=2) -> None:
        import cv2

        c, s = np.cos(b[6]), np.sin(b[6])
        local = np.array([[0.5, 0.5], [0.5, -0.5], [-0.5, -0.5], [-0.5, 0.5]]) * b[3:5]
        corners = b[:2] + local @ np.array([[c, s], [-s, c]])
        poly = self.px(corners).astype(np.int32)
        cv2.polylines(img, [poly], True, color, thickness, cv2.LINE_AA)
        front = self.px([b[:2], b[:2] + np.array([c, s]) * b[3] / 2]).astype(int)
        cv2.line(img, tuple(front[0]), tuple(front[1]), color, thickness, cv2.LINE_AA)

    def ego(self, img) -> None:
        import cv2

        car = self.px([[0.8, 0.85], [0.8, -0.85], [-3.4, -0.85], [-3.4, 0.85]]).astype(np.int32)
        cv2.fillPoly(img, [car], (210, 200, 190))


def label(img, text, xy, color, scale=0.55, placed=None):
    """A tag at ``xy``; skipped when it would cover a rectangle in ``placed`` (then appended)."""
    import cv2

    x, y = int(xy[0]), int(xy[1])
    (tw, th), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, scale, 1)
    x = min(max(x, 2), img.shape[1] - tw - 6)
    y = min(max(y, th + 6), img.shape[0] - 4)
    rect = (x - 3, y - th - 5, x + tw + 4, y + 4)
    if placed is not None:
        if any(not (rect[2] < r[0] or rect[0] > r[2] or rect[3] < r[1] or rect[1] > r[3]) for r in placed):
            return
        placed.append(rect)
    cv2.rectangle(img, (x - 3, y - th - 5), (x + tw + 4, y + 4), (18, 12, 8), -1)
    cv2.rectangle(img, (x - 3, y - th - 5), (x - 1, y + 4), color, -1)
    cv2.putText(img, text, (x + 2, y), cv2.FONT_HERSHEY_SIMPLEX, scale, (250, 246, 243), 1, cv2.LINE_AA)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--root", default="data/kitti_tracking")
    p.add_argument("--seq", default="0015")
    p.add_argument("--frame", type=int, default=120)
    p.add_argument("--lidar-config", default=str(REPO / "configs" / "kitti_pointpillars.yaml"))
    p.add_argument("--fusion-config", default=str(REPO / "configs" / "fusion.yaml"))
    p.add_argument("--lidar-checkpoint", required=True)
    p.add_argument("--fusion-checkpoint", required=True)
    p.add_argument("--camera-weights", required=True)
    p.add_argument("--min-score", type=float, default=0.3, help="detections drawn")
    p.add_argument("--yolo-conf", type=float, default=0.3)
    p.add_argument("--out", required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args(argv)

    import cv2
    import torch

    from perceptnet.models.builder import build_perceptnet
    from perceptnet.models.lidar_branch import points_to_pillars
    from perceptnet.models.mono3d import map_class_names
    from perceptnet.ros2.conversions import rgb_to_tensor
    from perceptnet.visualization.image_viz import draw_projected_boxes_3d

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    lcfg = yaml.safe_load(Path(args.lidar_config).read_text())
    fcfg = yaml.safe_load(Path(args.fusion_config).read_text())
    model = build_perceptnet(lcfg, fcfg, args.lidar_checkpoint, args.fusion_checkpoint, use_camera=True,
                             camera_weights=args.camera_weights, device=torch.device(args.device))
    cfg = model.cfg
    seq = KittiTrackingSequence(args.root, args.seq)
    f = args.frame
    bgr = cv2.imread(str(seq.image_path(f)))
    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    pts = seq.points(f)
    cv2.imwrite(str(out_dir / "photo.jpg"), bgr, [cv2.IMWRITE_JPEG_QUALITY, 92])

    # 1. the camera: YOLO's 2D boxes
    det2d = model.camera.detect(bgr, conf=args.yolo_conf)
    cls2d = map_class_names([model.camera.yolo.names[int(c)] for c in det2d["labels"]])
    img, placed = bgr.copy(), []
    rows = [r for r in zip(det2d["boxes"], cls2d, det2d["scores"]) if r[1] >= 0]
    for b, c, s in rows:
        x0, y0, x1, y1 = (int(round(v)) for v in b)
        cv2.rectangle(img, (x0, y0), (x1, y1), CLASS_BGR[c], 2, cv2.LINE_AA)
    for b, c, s in sorted(rows, key=lambda r: -(r[0][3] - r[0][1])):      # tallest (nearest) first
        label(img, f"{CLASS_NAMES[c]} {s:.0%}", (b[0], b[1] - 4), CLASS_BGR[c], 0.5, placed)
    cv2.imwrite(str(out_dir / "photo_yolo.png"), img)

    # 2. the LiDAR scan, its pillars and the network's scores, from above
    bev = Bev(cfg.pc_range)
    x0, y0, z0, x1, y1, z1 = cfg.pc_range
    inr = (pts[:, 0] >= x0) & (pts[:, 0] < x1) & (pts[:, 1] >= y0) & (pts[:, 1] < y1) & (pts[:, 2] >= z0) & (pts[:, 2] < z1)
    rng_pts = pts[inr]
    img = bev.blank()
    bev.points(img, rng_pts, ramp((rng_pts[:, 2] + 1.73 + 0.15) / 2.6), radius=2)
    bev.ego(img)
    cv2.imwrite(str(out_dir / "bev_points.png"), bev.crop(img))

    _, coords, num = points_to_pillars(torch.from_numpy(pts), cfg)
    coords, num = coords.numpy(), num.numpy()
    img = bev.blank()
    vx, vy = cfg.voxel_size[0], cfg.voxel_size[1]
    t = np.clip(np.log1p(num) / np.log1p(32), 0, 1)
    colors = ramp(0.25 + 0.75 * t)
    for (iy, ix), c in zip(coords, colors):                 # each pillar as its 0.16 m cell
        cx, cy = x0 + (ix + 0.5) * vx, y0 + (iy + 0.5) * vy
        q = bev.px([[cx + vx / 2, cy + vy / 2], [cx - vx / 2, cy - vy / 2]]).astype(int)
        cv2.rectangle(img, tuple(q[0]), tuple(q[1]), tuple(int(v) for v in c), -1)
    bev.ego(img)
    cv2.imwrite(str(out_dir / "bev_pillars.png"), bev.crop(img))

    with torch.no_grad():
        head = model.lidar([torch.from_numpy(pts)])
    logits = head["cls_preds"][0]                             # (A*C, H, W), channel = anchor * C + class
    C = cfg.num_classes
    prob = torch.sigmoid(logits.view(-1, C, *logits.shape[-2:])).amax(0).numpy()   # (C, H, W): rows y, cols x
    img = bev.blank().astype(np.float32)
    for c in range(C):
        m = prob[c].T[::-1, ::-1]                             # rows: x far to near; cols: y left to right
        m = cv2.resize(np.ascontiguousarray(m), (bev.w, bev.h), interpolation=cv2.INTER_LINEAR)
        m = np.maximum(m, cv2.GaussianBlur(m, (0, 0), 6) * 1.6)      # a glow around each peak
        a = np.clip((m - 0.04) / 0.4, 0, 1)[..., None]
        img = img * (1 - a) + np.array(CLASS_BGR[c], np.float32) * a
    img = img.astype(np.uint8)
    faint = (ramp((rng_pts[:, 2] + 1.73 + 0.15) / 2.6) * 0.45).astype(np.uint8)
    keep_bg = img.sum(-1) < sum(BG) + 30
    over = bev.blank()
    bev.points(over, rng_pts, faint)
    img[keep_bg] = np.maximum(img[keep_bg], over[keep_bg])
    bev.ego(img)
    cv2.imwrite(str(out_dir / "bev_heat.png"), bev.crop(img))

    # 3. the fused 3D detections, from above and in the image
    with torch.no_grad():
        out = model.predict(torch.from_numpy(pts), rgb_to_tensor(rgb), seq.calib, modality="fusion",
                            image_shape=rgb.shape[:2])
    keep = (out["scores"] >= args.min_score).cpu().numpy()
    boxes = out["boxes"].cpu().numpy()[keep]
    labels = out["labels"].cpu().numpy()[keep]
    scores = out["scores"].cpu().numpy()[keep]
    img = bev.blank()
    bev.points(img, rng_pts, (ramp((rng_pts[:, 2] + 1.73 + 0.15) / 2.6) * 0.7).astype(np.uint8), radius=2)
    for b, c in zip(boxes, labels):
        bev.box(img, b, CLASS_BGR[int(c)], 2)
    bev.ego(img)
    cv2.imwrite(str(out_dir / "bev_boxes.png"), bev.crop(img))
    img = bgr.copy()
    order = np.argsort(-np.hypot(boxes[:, 0], boxes[:, 1]))  # far first, near on top
    for k in order:
        img = draw_projected_boxes_3d(img, boxes[k][None], seq.calib, color=CLASS_BGR[int(labels[k])], thickness=2)
    cv2.imwrite(str(out_dir / "photo_3d.png"), img)

    stages = {"sequence": seq.seq, "frame": f, "points": int(len(pts)), "points_in_range": int(len(rng_pts)),
              "pillars": int(len(coords)), "yolo_boxes": int((cls2d >= 0).sum()),
              "detections": int(len(boxes)), "per_class": {CLASS_NAMES[c]: int((labels == c).sum()) for c in range(C)},
              "min_score": args.min_score, "heat_shape": list(prob.shape)}
    (out_dir / "stages.json").write_text(json.dumps(stages, indent=2))
    print(json.dumps(stages, indent=2))


if __name__ == "__main__":
    main()
