#!/usr/bin/env python
"""Choose the per-class fusion policy on dev from cached head outputs (plan A3, ADR-009).

    python scripts/select_fusion_policy.py --cache outputs/fusion_cache/h1_s0 outputs/fusion_cache/h1_s1 \
        --data-root /path/to/kitti

Inputs are the caches of ``scripts/cache_fusion_outputs.py``: one directory per seed, holding one
file per robustness scenario. The rule runs on the seeds' mean AP (ADR-009: decisions on
two-seed means); each seed's scores are in the report as well.
Each class can take one of these presets:

* geometric mean of LiDAR and head scores, refined box (the first fusion model's choice);
* head score, refined box;
* LiDAR score, refined box;
* passthrough: the LiDAR detections unchanged.

The rule was fixed before the results. A class takes the preset with the best Moderate 3D AP
on full sensors among those within 0.5 AP of LiDAR-only in every scenario; if none is, it
falls back to passthrough, which equals LiDAR-only by construction. Without an image the head
runs on zero-filled features (``no_camera: head``). It keeps that only if it is not below
LiDAR-only (mAP) in the camera-dropout scenarios; otherwise ``no_camera: lidar``. The chosen
combination is scored again in every scenario. A YAML snippet for configs/fusion.yaml and a
JSON report are written.

With ``--mapping`` (the devkit's drive mapping) a class's chosen preset must also beat LiDAR-only on
full sensors with a paired drive-level bootstrap interval above zero (seed means,
``perceptnet/evaluation/bootstrap.py``), or the class passes through. v1.2's cyclist re-scoring was
+6.05 on dev's two-seed means and −6.16 on val (ADR-001); A6 and later selections use the interval.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.data.kitti_dataset import KITTIDataset  # noqa: E402
from perceptnet.evaluation.kitti_eval import kitti_eval  # noqa: E402
from perceptnet.evaluation.runner import detections_to_anno  # noqa: E402
from perceptnet.models.perceptnet import POLICY_PRESETS, PerceptNet, parse_class_policy  # noqa: E402

PRESETS = POLICY_PRESETS
TOLERANCE = 0.5
CAMERA_DROPOUT = ("camera_dropout", "camera_dropout+lidar_drop_50")


class Decoder:
    """decode_refined without the network: the policy and no-camera mode as attributes."""

    def __init__(self, policy, no_camera):
        self.class_policy, self.no_camera, self.score_fusion = policy, no_camera, "geometric"

    def __call__(self, rec):
        if "cls_logits" not in rec or len(rec.get("boxes", [])) == 0:
            return {k: rec.get(k, torch.zeros((0, 7) if k == "boxes" else 0)) for k in ("boxes", "scores", "labels")}
        props = {k: rec[k] for k in ("boxes", "scores", "labels", "class_probs")}
        fused = {"cls_logits": rec["cls_logits"], "box_refine": rec["box_refine"]}
        return PerceptNet.decode_refined(self, props, fused, camera_used=rec["camera_used"])


def annotations(frames, decode, data, classes) -> list:
    """The decoded detections per frame, in the evaluator's format."""
    dt = []
    for rec in frames:
        out = decode(rec)
        fid = rec["frame_id"]
        dt.append(detections_to_anno(out["boxes"], out["scores"], out["labels"], data.get_calib(fid),
                                     data.get_image_shape(fid), classes))
    return dt


def bootstrap_gain(seeds_frames, decode, data, classes, gt, groups, cls, resamples=1000) -> dict:
    """Paired drive-level bootstrap of (``decode`` − LiDAR-only) Moderate 3D AP for ``cls``, seed means."""
    from perceptnet.evaluation.bootstrap import frame_statistics, paired_bootstrap

    lid = [frame_statistics(gt, annotations(f, lidar_only, data, classes), cls) for f in seeds_frames]
    fus = [frame_statistics(gt, annotations(f, decode, data, classes), cls) for f in seeds_frames]
    return paired_bootstrap(lid, fus, groups, n=resamples)


def evaluate(frames, decode, data, classes, gt) -> dict:
    """Moderate 3D AP R40 per class (and mAP) of the decoded detections."""
    dt = annotations(frames, decode, data, classes)
    # official 41-point sampling under-reports small sets; evaluate.py switches the same way
    res = kitti_eval(gt, dt, classes=classes, metrics=("3d",), interpolation="exact" if len(gt) < 100 else "official")
    aps = {c: float(res["3d"][c]["moderate"]["R40"]) for c in classes}
    return {**aps, "mAP": float(np.mean(list(aps.values())))}


def lidar_only(rec):
    return {k: rec.get(k, torch.zeros(0)) for k in ("boxes", "scores", "labels")}


def mean_rows(rows: list) -> dict:
    """Average ``{policy: {class: AP, "mAP": ...}}`` rows (one per seed)."""
    return {n: {k: float(np.mean([r[n][k] for r in rows])) for k in rows[0][n]} for n in rows[0]}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--cache", required=True, nargs="+",
                   help="directories of <scenario>.pt from cache_fusion_outputs.py, one per seed")
    p.add_argument("--data-root", required=True)
    p.add_argument("--mapping", default=None,
                   help="devkit mapping dir: a preset must also beat LiDAR-only with a drive-level bootstrap "
                        "interval above zero")
    p.add_argument("--resamples", type=int, default=1000)
    p.add_argument("--out", default=None,
                   help="report JSON (default: <cache>/policy.json; with several seeds, next to the first)")
    args = p.parse_args(argv)
    seeds = [{f.stem: torch.load(f, weights_only=False) for f in sorted(Path(d).glob("*.pt"))} for d in args.cache]
    for d, caches in zip(args.cache, seeds):
        if "full" not in caches:
            raise SystemExit(f"{d}: the cache needs the 'full' scenario")
    scenarios = [s for s in seeds[0] if all(s in c for c in seeds)]
    classes = tuple(seeds[0]["full"]["classes"])
    ids = [r["frame_id"] for r in seeds[0]["full"]["frames"]]
    for d, caches in zip(args.cache, seeds):
        if tuple(caches["full"]["classes"]) != classes or [r["frame_id"] for r in caches["full"]["frames"]] != ids:
            raise SystemExit(f"{d}: the seeds' caches must cover the same classes and frames")
    data = KITTIDataset(args.data_root, "training", classes=classes, frame_ids=ids, load_image=False)
    gt = [data.get_annotation(fid) for fid in ids]
    report = {"seeds": [str(d) for d in args.cache],
              "rule": f"best full-sensor AP within {TOLERANCE} AP of LiDAR-only in every scenario (seed means)"}
    per_seed = []
    for d, caches in zip(args.cache, seeds):
        rows = {}
        for scen in scenarios:
            frames = caches[scen]["frames"]
            row = {"lidar_only": evaluate(frames, lidar_only, data, classes, gt)}
            for name, preset in PRESETS.items():
                if name != "passthrough":
                    policy = parse_class_policy({c: preset for c in classes}, list(classes))
                    row[name] = evaluate(frames, Decoder(policy, "head"), data, classes, gt)
            rows[scen] = row
            print(d, scen, {k: round(v["mAP"], 2) for k, v in row.items()}, flush=True)
        per_seed.append(rows)
    report["scenarios"] = {scen: mean_rows([rows[scen] for rows in per_seed]) for scen in scenarios}
    if len(per_seed) > 1:
        report["per_seed"] = per_seed
    chosen = {}
    for c in classes:
        ok = [n for n in PRESETS if n != "passthrough"
              and all(r[n][c] >= r["lidar_only"][c] - TOLERANCE for r in report["scenarios"].values())]
        best = max(ok, key=lambda n: report["scenarios"]["full"][n][c]) if ok else "passthrough"
        if best != "passthrough" and report["scenarios"]["full"][best][c] < report["scenarios"]["full"]["lidar_only"][c]:
            best = "passthrough"                       # no better than LiDAR-only even with the camera
        if best != "passthrough" and args.mapping:     # the gain must hold up over drives, not only on average
            from perceptnet.data.drive_split import load_frame_drives
            from perceptnet.data.kitti_dataset import frame_number

            drives = load_frame_drives(args.mapping)
            policy_c = parse_class_policy({k: PRESETS[best] for k in classes}, list(classes))
            boot = bootstrap_gain([caches["full"]["frames"] for caches in seeds], Decoder(policy_c, "head"), data,
                                  classes, gt, [drives[frame_number(f)] for f in ids], c, args.resamples)
            report.setdefault("bootstrap", {})[c] = {"preset": best, **boot}
            print(f"{c}: {best} - LiDAR-only {boot['diff']:+.2f} [{boot['ci_low']:+.2f}, {boot['ci_high']:+.2f}]",
                  flush=True)
            if boot["ci_low"] <= 0:
                best = "passthrough"
        chosen[c] = best
    policy_cfg = {c: (dict(PRESETS[n]) if isinstance(PRESETS[n], dict) else PRESETS[n]) for c, n in chosen.items()}
    policy = parse_class_policy(policy_cfg, list(classes))
    # without an image: keep the head on zero-filled features only where it does not lose to LiDAR-only
    head_without_camera = {
        s: float(np.mean([evaluate(caches[s]["frames"], Decoder(policy, "head"), data, classes, gt)["mAP"]
                          for caches in seeds]))
        for s in CAMERA_DROPOUT if s in scenarios}
    no_camera = "head" if all(m >= report["scenarios"][s]["lidar_only"]["mAP"]
                              for s, m in head_without_camera.items()) else "lidar"
    report["head_without_camera_mAP"] = head_without_camera
    final = {}
    for scen in scenarios:
        fused = [evaluate(caches[scen]["frames"], Decoder(policy, no_camera), data, classes, gt) for caches in seeds]
        final[scen] = {"fusion": mean_rows([{"f": f} for f in fused])["f"],
                       "lidar_only": report["scenarios"][scen]["lidar_only"]}
        if len(seeds) > 1:
            final[scen]["fusion_per_seed"] = fused
    report.update({"chosen": chosen, "no_camera": no_camera, "chosen_policy_scores": final})
    default = Path(args.cache[0]) / "policy.json" if len(args.cache) == 1 else Path(args.cache[0]).parent / "policy.json"
    out = Path(args.out) if args.out else default
    out.write_text(json.dumps(report, indent=2) + "\n")
    print("\nchosen:", chosen, "no_camera:", no_camera)
    for scen, r in final.items():
        print(f"  {scen:30s} fusion mAP {r['fusion']['mAP']:6.2f}  LiDAR-only {r['lidar_only']['mAP']:6.2f}")
    print("\nconfigs/fusion.yaml:\n" + yaml.safe_dump({"fusion": {"class_policy": policy_cfg, "no_camera": no_camera}},
                                                      sort_keys=False, default_flow_style=None))
    print(f"report: {out}")


if __name__ == "__main__":
    main()
