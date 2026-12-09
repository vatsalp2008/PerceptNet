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

A release whose shipped configuration differs from the one measured first keeps those first
measurements beside the shipped ones, as ``*_dev_policy.json`` (v1.2: the fusion head with the
per-class policy chosen on dev, before every class was passed through). Their fusion rows are
labelled as such.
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
DEV_POLICY = "fusion, dev-chosen policy (not shipped)"
TRACKING_RUNS = {
    "fusion": "Fused detections",
    "fusion_spec": "Fused detections, the spec's tracker settings",
    "fusion_dev_policy": "Fused detections with the dev-chosen policy (not shipped)",
    "lidar": "LiDAR-only detections",
    "lidar_no_ego": "LiDAR-only detections, no ego-motion compensation (ablation)",
    "oracle": "Ground-truth boxes as detections (tracker upper bound)",
    "oracle_no_ego": "Ground-truth boxes, no ego-motion compensation (ablation)",
}
NUSCENES_RUNS = {   # outputs/eval/nuscenes_<name>.json, written by cluster/explorer/nuscenes.sbatch
    "zero_shot": "as trained on KITTI",
    "adapted": "sensor height aligned + 3 LiDAR sweeps",
    "sizes": "+ boxes scaled to nuScenes' mean sizes",
    "loose": "as trained, loose matching (IoU 0.5 / 0.25 / 0.25)",
}


def _fmt(aps: dict) -> str:
    return "(" + ", ".join(f"{k} {v:.2f}" for k, v in aps.items()) + ")"


def _load(path: Path):
    return json.loads(path.read_text()) if path.exists() else None


def _mod(res: dict, metric: str, cls: str, diff: str = "moderate", recall: str = "R40") -> float:
    return float(res[metric][cls][diff][recall])


def detection_section(val, nocam, cam2d, loose=None, dev_policy=None) -> list:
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
    dev = (dev_policy or {}).get("results", {})
    if "fusion" in dev:
        row(f"{DEV_POLICY[0].upper()}{DEV_POLICY[1:]} (3D AP)", dev["fusion"], "3d")
    if "fusion_no_camera" in dev:
        row("... its head, camera removed at test time (3D AP)", dev["fusion_no_camera"], "3d")
    out.append("")
    if loose:
        thr = loose.get("iou_thresholds") or {}
        out += [f"Loose matching ({', '.join(f'{k} {v}' for k, v in thr.items())}), 3D AP R40, Moderate:", "",
                "| Setting | " + " | ".join(CLASSES) + " | mAP |", "|---|---|---|---|---|"]
        names = {"lidar_only": "LiDAR only", "fusion": "Fusion" if not loose.get("dev_policy") else DEV_POLICY[0].upper() + DEV_POLICY[1:],
                 "camera_only": "Camera only (monocular fallback)"}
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
        title = f", {m['title']}" if m.get("title") else ""
        out += [f"**{m.get('gpu')}{title}** — torch {m.get('torch')}, TensorRT {m.get('tensorrt', '—')}; latency over "
                f"{m.get('frames_latency')} val frames, AP on {m.get('eval_frames') or 'no'} {m.get('eval_split') or 'val'} "
                f"frames.", "",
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
                        f"{_fmt(ap['pytorch_camera'])} vs the TensorRT FP16 camera {_fmt(ap['tensorrt_camera'])}"
                        + (f"; deployed ({pl['lidar_backend']} LiDAR engine and the camera engine) "
                           f"{_fmt(ap['deployed'])}" if "deployed" in ap else "") + ".", ""]
    return out


def robustness_section(rob, note: str = "") -> list:
    if not rob:
        return []
    return ["## Modality robustness — KITTI val (3D AP R40, Moderate)", "",
            f"_{rob['frames']} val frames; every corruption is seeded per frame, so models see identical inputs."
            f"{(' ' + note) if note else ''}_", "",
            format_robustness_table(rob["results"], classes=CLASSES), ""]


def nuscenes_section(edir: Path, val=None, suffix: str = "", fusion_name: str = "fusion") -> list:
    """Zero-shot test on nuScenes (the KITTI models unchanged), with KITTI val for reference.
    ``suffix``: read ``nuscenes_<run><suffix>.json``; ``fusion_name`` labels their fusion rows."""
    runs = [(title, d) for name, title in NUSCENES_RUNS.items()
            if (d := _load(edir / f"nuscenes_{name}{suffix}.json"))]
    if not runs:
        return []
    first = runs[0][1]
    gt = ", ".join(f"{c} {n}" for c, n in first["moderate_gt"].items())
    out = ["## Generalization — nuScenes-mini, zero-shot (3D AP R40, Moderate)", "",
           f"_{first['frames']} keyframes of {first['dataset']}: the front camera's field of view, KITTI's classes "
           f"and difficulty rules (Moderate objects: {gt}). Nothing is trained or tuned on nuScenes; "
           "Cyclist has too few objects to be more than indicative._", "",
           "| Data | Setting | Model | Car | Pedestrian | Cyclist |", "|---|---|---|---|---|---|"]
    if val:
        for mod in ("lidar_only", "fusion"):
            if mod in val["results"]:
                out.append(f"| KITTI val | reference | {mod} | "
                           + " | ".join(f"{_mod(val['results'][mod], '3d', c):.2f}" for c in CLASSES) + " |")
    for title, d in runs:
        for mod, res in d["results"].items():
            out.append(f"| nuScenes-mini | {title} | {fusion_name if mod == 'fusion' else mod} | "
                       + " | ".join(f"{_mod(res, '3d', c):.2f}" for c in CLASSES) + " |")
    out.append("")
    rows, seen = [], set()
    for title, d in runs:
        setting = (d.get("sweeps"), d.get("align_height"), d.get("size_adapt"))
        if not d.get("nuscenes_metrics") or setting in seen:
            continue                     # the same detections under another IoU threshold score the same here
        seen.add(setting)
        for mod, m in d["nuscenes_metrics"].items():
            ap = [f"{m['classes'][c]['mAP']:.1f}" if c in m["classes"] else "—" for c in CLASSES]
            s = m["summary"]
            rows.append(f"| {title} | {fusion_name if mod == 'fusion' else mod} | {s['mAP']:.1f} | " + " | ".join(ap)
                        + f" | {s['mATE']:.2f} | {s['mASE']:.2f} | {s['mAOE']:.2f} |")
    if rows:
        out += ["### The same detections, nuScenes metrics", "",
                "_nuScenes' own definitions: AP from matching by center distance (averaged over 0.5 / 1 / 2 / 4 m), "
                "and the errors of the matches at 2 m: ATE translation (m), ASE 1 − IoU of the sizes, AOE heading "
                "(rad). On KITTI's classes in the front camera's view; objects no sensor point hit, and those "
                "beyond 50 m (cars) or 40 m, are not counted. No velocity or attributes are predicted, so no NDS._", "",
                "| Setting | Model | mAP | Car | Pedestrian | Cyclist | mATE (m) | mASE | mAOE (rad) |",
                "|---|---|---|---|---|---|---|---|---|", *rows, ""]
    return out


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
        setting = []
        if d.get("tracking_profile"):
            setting.append(f"tracker profile `{d['tracking_profile']}`")
        trk_in = (d.get("detector") or {}).get("tracker_input")
        if isinstance(trk_in, dict) and trk_in:
            setting.append("tracker input " + ", ".join(f"{c}: {v}" for c, v in trk_in.items()))
        out += [f"### {title}", "", *([f"_{'; '.join(setting)}._", ""] if setting else []),
                format_mot_table(d["summary"]), ""]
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
    loose = _load(o / "eval" / "val_loose.json") or _load(o / "eval" / "val_loose_dev_policy.json")
    if loose is not None and not (o / "eval" / "val_loose.json").exists():
        loose["dev_policy"] = True
    lines += detection_section(val, _load(o / "eval" / "val_no_camera_head.json"),
                               _load(o / "eval" / "camera_2d.json"), loose,
                               _load(o / "eval" / "val_dev_policy.json"))
    by_rule = {r: d for r in ("head", "first_stage") if (d := _load(o / "eval" / f"val_score_{r}.json"))}
    lines += scoring_section(val, by_rule)
    lines += benchmark_section(sorted((o / "benchmark").glob("benchmark_*.json")))
    if (o / "robustness" / "val.json").exists():
        lines += robustness_section(_load(o / "robustness" / "val.json"))
    else:
        lines += robustness_section(_load(o / "robustness" / "val_dev_policy.json"),
                                    "The fusion column is the head with the dev-chosen policy (not shipped); the "
                                    "shipped fusion model passes every class through, so it equals the LiDAR-only "
                                    "column except with the LiDAR missing.")
    if any((o / "eval").glob("nuscenes_*_dev_policy.json")):
        lines += nuscenes_section(o / "eval", val, "_dev_policy", DEV_POLICY)
    else:
        lines += nuscenes_section(o / "eval", val)
    lines += tracking_section(o / "tracking")
    out = Path(args.out) if args.out else o / "RESULTS.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
