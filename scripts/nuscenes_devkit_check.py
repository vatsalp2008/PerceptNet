#!/usr/bin/env python
"""Check our nuScenes metrics against the official devkit (ADR-013, as ADR-008 does for KITTI).

    python scripts/nuscenes_devkit_check.py --root /path/to/nuscenes \\
        --infos /path/to/nuscenes/perceptnet/nuscenes_infos_nuscenes_val.pkl --out-dir /tmp/devkit_check

Builds seeded synthetic detections for every val keyframe from its ground truth: most objects found
with jittered position, size, heading and velocity, some missed, plus false positives near and far,
with scores that favour the real ones. Scores them with ``perceptnet.evaluation.nuscenes_metrics``
in the vehicle frame, writes them as a devkit submission in the global frame, and runs
``nuscenes.eval.detection.evaluate.DetectionEval`` (``pip install nuscenes-devkit``) on it. Prints
both side by side and exits non-zero if mAP or NDS differ by more than ``--tol`` points or a TP
error by more than ``--tol-err``. ``--ours-only`` skips the devkit (no install needed).
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.nuscenes_dataset import quaternion_to_matrix  # noqa: E402
from perceptnet.data.nuscenes_infos import DETECTION_CLASSES  # noqa: E402
from perceptnet.data.nuscenes_native import NuScenesNativeDataset  # noqa: E402
from perceptnet.evaluation.nuscenes_metrics import default_attribute, nuscenes_eval  # noqa: E402

ERRORS = {"ATE": "trans_err", "ASE": "scale_err", "AOE": "orient_err", "AVE": "vel_err", "AAE": "attr_err"}


def synthetic_detections(gt: dict, rng: np.random.Generator) -> dict:
    """Detections built from one keyframe's ground truth (see the module docstring)."""
    boxes, names, vel = [], [], []
    scores = []
    seen = np.asarray(gt["num_points"]) > 0
    for b, n, v, s in zip(gt["boxes_lidar"], gt["name"], gt["velocity"], seen):
        if not s or rng.random() > 0.8:
            continue
        b = np.array(b, dtype=float)
        b[:2] += rng.normal(0, 0.3 if rng.random() < 0.8 else 1.5, 2)
        b[3:6] *= np.exp(rng.normal(0, 0.1, 3))
        b[6] += rng.normal(0, 0.15) + (math.pi if rng.random() < 0.05 else 0.0)
        v = np.where(np.isfinite(v), v, 0.0) + rng.normal(0, 0.5, 2)
        boxes.append(b)
        names.append(n)
        vel.append(v)
        scores.append(rng.uniform(0.3, 1.0))
    for _ in range(int(rng.integers(0, 6))):                 # false positives anywhere in range
        n = str(rng.choice(DETECTION_CLASSES))
        boxes.append(np.r_[rng.uniform(-45, 45, 2), 1.0, 2.0, 1.0, 1.5, rng.uniform(-math.pi, math.pi)])
        names.append(n)
        vel.append(rng.normal(0, 1, 2))
        scores.append(rng.uniform(0.05, 0.6))
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 7)
    vel = np.asarray(vel, dtype=float).reshape(-1, 2)
    names = np.asarray(names, dtype=object)
    return {"name": names, "boxes_lidar": boxes, "score": np.asarray(scores, dtype=float), "velocity": vel,
            "attribute": np.array([default_attribute(n, v) for n, v in zip(names, vel)], dtype=object)}


def yaw_quaternion(yaw: float):
    return [math.cos(yaw / 2), 0.0, 0.0, math.sin(yaw / 2)]


def quat_mul(a, b):
    w1, x1, y1, z1 = a
    w2, x2, y2, z2 = b
    return [w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2, w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2, w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2]


def to_submission(token: str, det: dict, ego: dict) -> list:
    """One keyframe's detections in the devkit's global-frame submission format."""
    R = quaternion_to_matrix(ego["rotation"])
    t = np.asarray(ego["translation"], dtype=float)
    out = []
    for b, n, s, v, a in zip(det["boxes_lidar"], det["name"], det["score"], det["velocity"], det["attribute"]):
        center = R @ b[:3] + t
        vg = R[:2, :2] @ np.asarray(v, dtype=float)
        out.append({"sample_token": token, "translation": center.tolist(), "size": [float(b[4]), float(b[3]),
                    float(b[5])], "rotation": quat_mul(list(ego["rotation"]), yaw_quaternion(float(b[6]))),
                    "velocity": vg.tolist(), "detection_name": str(n), "detection_score": float(s),
                    "attribute_name": str(a)})
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--infos", required=True, help="val records (the devkit scores the whole val split)")
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--tol", type=float, default=0.2, help="largest mAP / NDS difference allowed (points)")
    p.add_argument("--tol-err", type=float, default=0.01, help="largest TP-error difference allowed")
    p.add_argument("--ours-only", action="store_true")
    args = p.parse_args(argv)

    ds = NuScenesNativeDataset(args.root, args.infos)
    rng = np.random.default_rng(args.seed)
    gts = [ds.get_annotation(i) for i in range(len(ds))]
    dts = [synthetic_detections(g, rng) for g in gts]
    ours = nuscenes_eval(gts, dts, DETECTION_CLASSES)
    print(f"ours: mAP {ours['summary']['mAP']:.2f}, NDS {ours['summary']['NDS']:.2f} on {len(gts)} keyframes")
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    (out / "ours.json").write_text(json.dumps(ours, indent=2, default=float))
    if args.ours_only:
        return

    from nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    nusc = NuScenes(version=args.version, dataroot=args.root, verbose=False)
    results = {}
    for g, d in zip(gts, dts):
        token = g["frame_id"]
        sd = nusc.get("sample_data", nusc.get("sample", token)["data"]["LIDAR_TOP"])
        results[token] = to_submission(token, d, nusc.get("ego_pose", sd["ego_pose_token"]))
    sub = out / "submission.json"
    sub.write_text(json.dumps({"meta": {"use_camera": False, "use_lidar": True, "use_radar": False, "use_map": False,
                                        "use_external": False}, "results": results}))
    ev = DetectionEval(nusc, config=config_factory("detection_cvpr_2019"), result_path=str(sub), eval_set="val",
                       output_dir=str(out / "devkit"), verbose=False)
    metrics, _ = ev.evaluate()
    dk = metrics.serialize()
    (out / "devkit.json").write_text(json.dumps(dk, indent=2, default=float))

    bad = []
    rows = [f"{'':22s} {'ours':>8s} {'devkit':>8s}"]

    def compare(label, a, b, tol):
        rows.append(f"{label:22s} {a:8.3f} {b:8.3f}")
        if not (np.isnan(a) and np.isnan(b)) and not abs(a - b) <= tol:
            bad.append(label)

    compare("mAP", ours["summary"]["mAP"], 100 * dk["mean_ap"], args.tol)
    compare("NDS", ours["summary"]["NDS"], 100 * dk["nd_score"], args.tol)
    for name, key in ERRORS.items():
        compare(f"m{name}", ours["summary"][f"m{name}"], dk["tp_errors"][key], args.tol_err)
    for c in DETECTION_CLASSES:
        compare(f"AP {c}", ours["classes"][c]["mAP"], 100 * dk["mean_dist_aps"][c], args.tol)
    print("\n".join(rows))
    if bad:
        raise SystemExit(f"our metric differs from the devkit on: {', '.join(bad)}")
    print("our nuScenes metric agrees with the devkit")


if __name__ == "__main__":
    main()
