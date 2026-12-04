#!/usr/bin/env python
"""Collect PerceptNet's result files into one Markdown report.

    python scripts/report.py                     # reads outputs/, writes outputs/RESULTS.md
    python scripts/report.py --outputs results   # the copies kept in git: results/RESULTS.md

Every number comes straight from the JSON the evaluation scripts write, so the README
tables can be copied from this report instead of retyped. Sections whose files are
missing are skipped:

    outputs/eval/val.json                 scripts/evaluate.py (LiDAR only / fusion / fusion, camera removed)
    outputs/eval/val_no_camera_head.json  scripts/evaluate.py on the head trained without images (ablation)
    outputs/eval/camera_2d.json           scripts/train_camera.py evaluate (YOLO 2D AP)
    outputs/eval/val_loose.json           scripts/evaluate.py --iou-thresholds (loose matching)
    outputs/eval/val_score_*.json         scripts/evaluate.py --score-fusion head|first_stage (ablation)
    outputs/benchmark/benchmark_*.json    scripts/benchmark.py (one per GPU)
    outputs/robustness/val.json           scripts/robustness.py
    outputs/tracking/*.json               scripts/track.py
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.evaluation.kitti_mot import format_mot_table  # noqa: E402
from perceptnet.evaluation.robustness_study import format_robustness_table  # noqa: E402

CLASSES = ("Car", "Pedestrian", "Cyclist")
DIFFS = ("easy", "moderate", "hard")
TRACKING_RUNS = {
    "fusion": "Fused detections",
    "lidar": "LiDAR-only detections",
    "lidar_no_ego": "LiDAR-only detections, no ego-motion compensation (ablation)",
    "oracle": "Ground-truth boxes as detections (tracker upper bound)",
    "oracle_no_ego": "Ground-truth boxes, no ego-motion compensation (ablation)",
}


def _fmt(aps: dict) -> str:
    return "(" + ", ".join(f"{k} {v:.2f}" for k, v in aps.items()) + ")"


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _mod(res: dict, metric: str, cls: str, diff: str = "moderate", recall: str = "R40") -> float:
    return float(res[metric][cls][diff][recall])


def detection_section(val, nocam, cam2d, loose=None) -> list:
    out = ["## Detection — KITTI val (Moderate, AP R40)", ""]
    meta = []
    if val:
        meta.append(f"{val['frames']} val frames, {val['interpolation']} interpolation")
    if cam2d:
        meta.append(f"camera: {Path(str(cam2d['weights'])).name} on {cam2d['frames']} frames")
    if meta:
        out += ["_" + "; ".join(meta) + "._", ""]
    out += ["| Setting | " + " | ".join(f"{c}" for c in CLASSES) + " | mAP |", "|---|---|---|---|---|"]

    def row(name, res, metric):
        aps = [_mod(res, metric, c) for c in CLASSES]
        out.append(f"| {name} | " + " | ".join(f"{a:.2f}" for a in aps) + f" | {np.mean(aps):.2f} |")
        return aps

    if cam2d:
        row("Camera only (2D AP, YOLO v8m)", cam2d["results"], "2d")
    rows = val["results"] if val else {}
    lid = row("LiDAR only (3D AP)", rows["lidar_only"], "3d") if "lidar_only" in rows else None
    fus = row("**Fusion (3D AP)**", rows["fusion"], "3d") if "fusion" in rows else None
    if lid and fus:
        d = [f - lo for f, lo in zip(fus, lid)]
        out.append("| Δ fusion − LiDAR | " + " | ".join(f"{x:+.2f}" for x in d) + f" | {np.mean(d):+.2f} |")
    if "fusion_no_camera" in rows:
        row("Fusion head, camera removed at test time (3D AP)", rows["fusion_no_camera"], "3d")
    if nocam and "fusion_no_camera" in nocam.get("results", {}):
        row("Second stage trained without camera (ablation, 3D AP)", nocam["results"]["fusion_no_camera"], "3d")
    if "camera_only" in rows:
        row("Camera only, monocular 3D fallback (3D AP)", rows["camera_only"], "3d")
    out.append("")
    if loose:
        thr = loose.get("iou_thresholds") or {}
        out += [f"Loose matching ({', '.join(f'{k} {v}' for k, v in thr.items())}), 3D AP R40, Moderate:", "",
                "| Setting | " + " | ".join(CLASSES) + " | mAP |", "|---|---|---|---|---|"]
        names = {"lidar_only": "LiDAR only", "fusion": "Fusion", "camera_only": "Camera only (monocular fallback)"}
        for k, res in loose["results"].items():
            row(names.get(k, k), res, "3d")
        out.append("")

    if rows:
        out += ["### Per difficulty (AP R40)", "",
                "| Model | Metric | " + " | ".join(f"{c} E / M / H" for c in CLASSES) + " |",
                "|---|---|---|---|---|"]
        for name, res in rows.items():
            for metric in ("3d", "bev"):
                cells = [" / ".join(f"{_mod(res, metric, c, d):.1f}" for d in DIFFS) for c in CLASSES]
                out.append(f"| {name} | {metric.upper()} | " + " | ".join(cells) + " |")
        if val.get("summary"):
            out += ["", "Inference time in the evaluation loop (incl. data on GPU, decode, NMS): " + ", ".join(
                f"{k} {v['ms_per_frame']:.0f} ms/frame" for k, v in val["summary"].items()) + "."]
        out.append("")
    return out


def scoring_section(val, by_rule: dict) -> list:
    """Same second stage, three scoring rules: what the refinement and the rescoring each add."""
    rows = (val or {}).get("results", {})
    if "fusion" not in rows or not by_rule:
        return []
    out = ["### Where the fusion gain comes from (3D AP R40, Moderate)", "",
           "_Same LiDAR proposals, same refined boxes; only the score that ranks them changes._", "",
           "| Second-stage scoring | " + " | ".join(CLASSES) + " | mAP |", "|---|---|---|---|---|"]

    def row(name, res):
        aps = [_mod(res, "3d", c) for c in CLASSES]
        out.append(f"| {name} | " + " | ".join(f"{a:.2f}" for a in aps) + f" | {np.mean(aps):.2f} |")

    if "lidar_only" in rows:
        row("none: LiDAR boxes and scores (LiDAR only)", rows["lidar_only"])
    names = {"first_stage": "LiDAR scores, refined boxes", "head": "fusion-head scores, refined boxes"}
    for rule in ("first_stage", "head"):
        if rule in by_rule:
            row(names[rule], by_rule[rule]["results"]["fusion"])
    row(f"geometric mean of both, refined boxes (default{', ' + val['score_fusion'] if val.get('score_fusion') else ''})",
        rows["fusion"])
    return out + [""]


def benchmark_section(files) -> list:
    if not files:
        return []
    spec = importlib.util.spec_from_file_location("benchmark", REPO / "scripts" / "benchmark.py")
    bench = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(bench)
    out = ["## Inference benchmark — PointPillars, single frame", ""]
    for f in files:
        d = _load(f)
        m = d.get("meta", {})
        out += [f"**{m.get('gpu')}** — torch {m.get('torch')}, TensorRT {m.get('tensorrt', '—')}; latency over "
                f"{m.get('frames_latency')} val frames, AP on {m.get('eval_frames') or 'no'} val frames.", "",
                bench.format_table(d["results"], CLASSES), ""]
        if d.get("pipeline"):
            pl = d["pipeline"]
            rule = f" ({pl['lidar_backend_rule']})" if pl.get("lidar_backend_rule") else ""
            out += ["Full pipeline per frame, stage by stage (each stage synchronized; camera and LiDAR "
                    f"could overlap on separate streams). LiDAR backend: {pl['lidar_backend']}{rule}.", "",
                    bench.format_pipeline_table(pl["stages"], pl["lidar_backend"],
                                                pl.get("camera_backend", "PyTorch FP32")), ""]
            ap = pl.get("fusion_ap3d_moderate_R40")
            if ap:
                out += [f"Fusion 3D AP (Moderate, R40) on {ap['frames']} val frames with the PyTorch camera "
                        f"{_fmt(ap['pytorch_camera'])} vs the TensorRT FP16 camera {_fmt(ap['tensorrt_camera'])}.", ""]
    return out


def robustness_section(rob) -> list:
    if not rob:
        return []
    return ["## Modality robustness — KITTI val (3D AP R40, Moderate)", "",
            f"_{rob['frames']} val frames; every corruption is seeded per frame, so models see identical inputs._", "",
            format_robustness_table(rob["results"], classes=CLASSES), ""]


def tracking_section(tdir: Path) -> list:
    out = []
    for name, title in TRACKING_RUNS.items():
        d = _load(tdir / f"{name}.json")
        if not d:
            continue
        if not out:
            out = ["## Tracking — KITTI tracking val (AB3DMOT's 11 sequences)", ""]
            out += [f"_{d.get('protocol', 'KITTI 3D MOT')}; MOTA etc. at the best track-score threshold, "
                    "sAMOTA / AMOTA / AMOTP averaged over 40 recall levels._", ""]
        out += [f"### {title}", "", format_mot_table(d["summary"]), ""]
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--outputs", default=str(REPO / "outputs"))
    p.add_argument("--out", default=None, help="default: <outputs>/RESULTS.md")
    args = p.parse_args(argv)
    o = Path(args.outputs)
    try:
        shown = o.resolve().relative_to(REPO)
    except ValueError:
        shown = o
    lines = ["# PerceptNet — measured results", "",
             f"Generated by `scripts/report.py` from the JSON files under `{shown}/`.", ""]
    val = _load(o / "eval" / "val.json")
    lines += detection_section(val, _load(o / "eval" / "val_no_camera_head.json"),
                               _load(o / "eval" / "camera_2d.json"), _load(o / "eval" / "val_loose.json"))
    by_rule = {r: d for r in ("head", "first_stage") if (d := _load(o / "eval" / f"val_score_{r}.json"))}
    lines += scoring_section(val, by_rule)
    lines += benchmark_section(sorted((o / "benchmark").glob("benchmark_*.json")))
    lines += robustness_section(_load(o / "robustness" / "val.json"))
    lines += tracking_section(o / "tracking")
    out = Path(args.out) if args.out else o / "RESULTS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
