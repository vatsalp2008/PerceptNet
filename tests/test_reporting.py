"""Reporting tools: training-curve plots, BEV plots, benchmark table."""

import importlib.util
import json
from pathlib import Path

import numpy as np

REPO = Path(__file__).parents[1]


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def fake_results(ap):
    return {"3d": {c: {"moderate": {"R40": ap}} for c in ("Car", "Pedestrian", "Cyclist")}}


def test_plot_training_writes_png(tmp_path):
    run = tmp_path / "run"
    run.mkdir()
    recs = [{"type": "train", "epoch": 1, "step": s, "loss": 1.0 / s, "cls_loss": 0.5 / s, "box_loss": 0.3 / s,
             "dir_loss": 0.2 / s} for s in range(1, 60)]
    recs += [{"type": "eval", "epoch": e, "results": fake_results(10.0 * e)} for e in (1, 2)]
    (run / "metrics.jsonl").write_text("\n".join(json.dumps(r) for r in recs))
    out = tmp_path / "curves.png"
    load_script("plot_training").main([str(run / "metrics.jsonl"), "--out", str(out)])
    assert out.stat().st_size > 10_000


def test_bev_plot_draws_boxes(tmp_path):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from perceptnet.visualization.bev_viz import plot_bev

    fig, ax = plt.subplots()
    box = np.array([[10.0, 2.0, -1.0, 3.9, 1.6, 1.5, 0.3]])
    plot_bev(ax, np.random.default_rng(0).random((100, 4)) * 20, box, box, [0], [0.9])
    assert len(ax.lines) == 4                     # GT + pred outline, each with a heading tick
    fig.savefig(tmp_path / "bev.png")


def test_benchmark_table_reports_drop_vs_fp32():
    fmt = load_script("benchmark").format_table
    lat = {"p50_ms": 10.0, "p99_ms": 12.0, "fps": 100.0}
    rows = {
        "torch-gpu": {"end_to_end": lat, "dense": lat, "ap3d_moderate_R40": {"Car": 80.0}, "map3d_moderate_R40": 60.0},
        "trt-int8": {"end_to_end": lat, "dense": lat, "ap3d_moderate_R40": {"Car": 79.0}, "map3d_moderate_R40": 58.5},
    }
    table = fmt(rows, ("Car",))
    assert "| Car AP drop vs FP32 | +0.00 | -1.00 |" in table
    assert "| mAP drop vs FP32 | +0.00 | -1.50 |" in table


def test_pipeline_ships_fastest_backend_within_the_accuracy_budget():
    pick = load_script("benchmark").deployable_backend

    def row(p50, car=None):
        r = {"end_to_end": {"p50_ms": p50}}
        if car is not None:
            r["ap3d_moderate_R40"] = {"Car": car}
        return r

    rows = {"torch-cpu": row(600.0), "torch-gpu": row(12.0, 73.1), "trt-fp16": row(9.3, 73.1),
            "trt-int8": row(8.1, 72.1)}
    assert pick(rows) == "trt-fp16"                          # INT8 is faster but loses 1.0 Car AP (ADR-004)
    rows["trt-int8"] = row(8.1, 72.5)
    assert pick(rows) == "trt-int8"                          # within the AP limit and 13% faster
    rows["trt-int8"] = row(8.9, 72.5)
    assert pick(rows) == "trt-fp16"                          # within the AP limit but only 4% faster
    assert pick({k: row(v["end_to_end"]["p50_ms"]) for k, v in rows.items()}) == "trt-fp16"   # AP not measured
    assert pick({"torch-gpu": row(12.0, 73.1), "trt-fp32": row(11.5, 73.1)}) == "torch-gpu"   # 4%: stays


def test_every_class_must_stay_within_the_accuracy_budget():
    # 2026-12-06: INT8 in the end-to-end engine was 20% faster than FP16 but lost 1.5 AP on
    # pedestrians and cyclists; the rule now bounds every class, not only Car (ADR-004)
    pick = load_script("benchmark").deployable_backend

    def row(p50, car, ped, cyc):
        return {"end_to_end": {"p50_ms": p50}, "ap3d_moderate_R40": {"Car": car, "Pedestrian": ped, "Cyclist": cyc}}

    rows = {"torch-gpu": row(14.6, 75.33, 44.92, 59.22), "trt-fp16": row(10.0, 75.33, 44.87, 58.93),
            "trt-e2e-fp16": row(2.05, 75.31, 44.89, 59.11), "trt-e2e-int8": row(1.63, 74.68, 43.33, 57.69)}
    assert pick(rows) == "trt-e2e-fp16"                      # INT8: Car within, Ped / Cyc 1.6 AP down
    rows["trt-e2e-int8"] = row(1.63, 74.68, 44.40, 58.70)
    assert pick(rows) == "trt-e2e-int8"                      # every class within a point, 20% faster


def test_benchmark_report_gives_the_deployed_pipelines_fusion_ap(tmp_path):
    report = load_script("report")
    stages = {k: {"p50_ms": 1.0, "p95_ms": 1.2, "p99_ms": 1.4, "mean_ms": 1.0}
              for k in ("camera", "lidar", "fusion", "tracking", "end_to_end")}
    stages["end_to_end"]["fps"] = 100.0
    ap = {"Car": 81.25, "Pedestrian": 51.25, "Cyclist": 55.9}
    f = tmp_path / "benchmark_GPU.json"
    f.write_text(json.dumps({"meta": {"gpu": "GPU"}, "results": {"torch-gpu": {}}, "pipeline": {
        "lidar_backend": "trt-int8", "camera_backend": "TensorRT FP16", "stages": stages,
        "fusion_ap3d_moderate_R40": {"pytorch_camera": ap, "tensorrt_camera": ap,
                                     "deployed": {**ap, "Car": 80.9}, "frames": 3769}}}))
    text = "\n".join(report.benchmark_section([f]))
    assert "deployed (trt-int8 LiDAR engine and the camera engine) (Car 80.90, Pedestrian 51.25" in text


def test_report_collects_result_files(tmp_path):
    def kitti(ap):
        return {m: {c: {d: {"R40": ap, "R11": ap} for d in ("easy", "moderate", "hard")}
                    for c in ("Car", "Pedestrian", "Cyclist")} for m in ("3d", "bev", "2d")}

    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "val.json").write_text(json.dumps({
        "frames": 3769, "interpolation": "official",
        "summary": {"lidar_only": {"ms_per_frame": 50.0}, "fusion": {"ms_per_frame": 90.0}},
        "results": {"lidar_only": kitti(60.0), "fusion": kitti(63.0)}}))
    (tmp_path / "eval" / "camera_2d.json").write_text(json.dumps({"weights": "/x/best.pt", "frames": 3769,
                                                                  "results": kitti(80.0)}))
    (tmp_path / "eval" / "val_score_first_stage.json").write_text(json.dumps({"results": {"fusion": kitti(61.0)}}))
    (tmp_path / "tracking").mkdir()
    mot = {k: 0.5 for k in ("sAMOTA", "AMOTA", "AMOTP", "MOTA", "MOTP", "MT", "ML", "recall", "precision")}
    mot.update(IDS=3, FRAG=4)
    (tmp_path / "tracking" / "lidar.json").write_text(json.dumps({"protocol": "p", "summary": {"Car": mot}}))
    out = tmp_path / "RESULTS.md"
    load_script("report").main(["--outputs", str(tmp_path), "--out", str(out)])
    text = out.read_text()
    assert "| LiDAR only (3D AP) | 60.00 | 60.00 | 60.00 | 60.00 |" in text
    assert "| Δ fusion − LiDAR | +3.00 | +3.00 | +3.00 | +3.00 |" in text
    assert "Camera only (2D AP" in text and "| Car | 50.00 |" in text
    assert "Inference benchmark" not in text            # no benchmark file: section skipped
    assert "| LiDAR scores, refined boxes | 61.00 | 61.00 | 61.00 | 61.00 |" in text
    assert "fusion-head scores" not in text              # that ablation file is missing: row skipped


def test_collect_results_copies_result_files_without_machine_paths(tmp_path):
    collect = load_script("collect_results")
    src, dst = tmp_path / "outputs", tmp_path / "results"
    (src / "eval").mkdir(parents=True)
    (src / "eval" / "val.json").write_text(json.dumps({"checkpoints": {
        "lidar": "/scratch/someone/perceptnet_runs/pointpillars/pointpillars.pth",
        "data": "/scratch/someone/kitti/training",
        "local": str(collect.REPO / "checkpoints" / "fusion_head.pth"),
        "other": "/home/someone/elsewhere/best.pt",
        "relative": "checkpoints/x.pth"}, "frames": 3769}))
    (src / "eval" / "preview.json").write_text("{}")       # not a final result file: left behind
    copied = collect.collect(src, dst)
    assert [c.relative_to(dst).as_posix() for c in copied] == ["eval/val.json"]
    ck = json.loads((dst / "eval" / "val.json").read_text())["checkpoints"]
    assert ck == {"lidar": "$RUNS/pointpillars/pointpillars.pth", "data": "$DATA_ROOT/training",
                  "local": "checkpoints/fusion_head.pth", "other": "best.pt", "relative": "checkpoints/x.pth"}


def test_report_nuscenes_section_with_kitti_reference(tmp_path):
    def kitti(ap):
        return {m: {c: {d: {"R40": ap, "R11": ap} for d in ("easy", "moderate", "hard")}
                    for c in ("Car", "Pedestrian", "Cyclist")} for m in ("3d", "bev")}

    (tmp_path / "eval").mkdir()
    (tmp_path / "eval" / "val.json").write_text(json.dumps({"frames": 3769, "interpolation": "official",
                                                            "summary": {}, "results": {"lidar_only": kitti(70.0)}}))
    def nusc(ap):
        return {"lidar_only": {"classes": {c: {"mAP": ap} for c in ("Car", "Pedestrian")},
                               "summary": {"mAP": ap, "mATE": 0.5, "mASE": 0.25, "mAOE": 0.75}}}

    for name, ap, size_adapt in (("zero_shot", 2.0, False), ("sizes", 20.0, True), ("loose", 30.0, False)):
        (tmp_path / "eval" / f"nuscenes_{name}.json").write_text(json.dumps({
            "dataset": "nuScenes v1.0-mini", "frames": 404, "moderate_gt": {"Car": 900, "Pedestrian": 600, "Cyclist": 20},
            "sweeps": 1, "align_height": False, "size_adapt": size_adapt,
            "results": {"lidar_only": kitti(ap)}, "nuscenes_metrics": nusc(ap)}))
    out = tmp_path / "RESULTS.md"
    load_script("report").main(["--outputs", str(tmp_path), "--out", str(out)])
    text = out.read_text()
    assert "## Generalization — nuScenes-mini" in text and "Car 900, Pedestrian 600, Cyclist 20" in text
    assert "| KITTI val | reference | lidar_only | 70.00 | 70.00 | 70.00 |" in text
    assert "| nuScenes-mini | as trained on KITTI | lidar_only | 2.00 | 2.00 | 2.00 |" in text
    assert "| nuScenes-mini | + boxes scaled to nuScenes' mean sizes | lidar_only | 20.00 |" in text
    assert "sensor height aligned" not in text                     # that run is missing: row skipped
    assert "| as trained on KITTI | lidar_only | 2.0 | 2.0 | 2.0 | — | 0.50 | 0.25 | 0.75 |" in text
    assert "| + boxes scaled to nuScenes' mean sizes | lidar_only | 20.0 |" in text
    assert "| as trained, loose matching" not in text.split("nuScenes metrics")[1]   # same detections as zero_shot
