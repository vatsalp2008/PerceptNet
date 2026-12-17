#!/usr/bin/env python
"""Step 2 of the devkit check (see scripts/nuscenes_devkit_check.py): run the official nuScenes devkit
on ``submission.json`` and compare with ``ours.json``. Needs only ``nuscenes-devkit`` (no torch).

    python scripts/nuscenes_devkit_eval.py --root /path/to/nuscenes --out-dir /tmp/devkit_check

Exits non-zero if mAP or NDS differ by more than ``--tol`` points, or a mean TP error by more than
``--tol-err``. Per-class AP differences are printed too.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
           "pedestrian", "traffic_cone")
ERRORS = {"ATE": "trans_err", "ASE": "scale_err", "AOE": "orient_err", "AVE": "vel_err", "AAE": "attr_err"}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--root", required=True)
    p.add_argument("--version", default="v1.0-trainval")
    p.add_argument("--out-dir", required=True)
    p.add_argument("--tol", type=float, default=0.2)
    p.add_argument("--tol-err", type=float, default=0.01)
    args = p.parse_args(argv)

    from nuscenes import NuScenes
    from nuscenes.eval.detection.config import config_factory
    from nuscenes.eval.detection.evaluate import DetectionEval

    out = Path(args.out_dir)
    nusc = NuScenes(version=args.version, dataroot=args.root, verbose=False)
    ev = DetectionEval(nusc, config=config_factory("detection_cvpr_2019"), result_path=str(out / "submission.json"),
                       eval_set="val", output_dir=str(out / "devkit"), verbose=False)
    metrics, _ = ev.evaluate()
    dk = metrics.serialize()
    (out / "devkit.json").write_text(json.dumps(dk, indent=2, default=float))
    ours = json.loads((out / "ours.json").read_text())

    bad, rows = [], [f"{'':24s} {'ours':>9s} {'devkit':>9s} {'diff':>8s}"]

    def compare(label, a, b, tol):
        a, b = float(a), float(b)
        both_nan = math.isnan(a) and math.isnan(b)
        diff = 0.0 if both_nan else a - b
        rows.append(f"{label:24s} {a:9.3f} {b:9.3f} {diff:+8.3f}")
        if not both_nan and not abs(diff) <= tol:
            bad.append(label)

    compare("mAP", ours["summary"]["mAP"], 100 * dk["mean_ap"], args.tol)
    compare("NDS", ours["summary"]["NDS"], 100 * dk["nd_score"], args.tol)
    for name, key in ERRORS.items():
        compare(f"m{name}", ours["summary"][f"m{name}"], dk["tp_errors"][key], args.tol_err)
    for c in CLASSES:
        compare(f"AP {c}", ours["classes"][c]["mAP"], 100 * dk["mean_dist_aps"][c], args.tol)
    print("\n".join(rows))
    if bad:
        raise SystemExit(f"our metric differs from the devkit on: {', '.join(bad)}")
    print("our nuScenes metric agrees with the devkit")


if __name__ == "__main__":
    main()
