"""scripts/registry.py: run folders and val-use records become experiments/*.csv (ADR-009)."""

import csv
import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("registry", REPO / "scripts" / "registry.py")
registry = importlib.util.module_from_spec(spec)
spec.loader.exec_module(registry)


def ap_results(car, ped, cyc):
    return {"3d": {c: {"moderate": {"R40": v}} for c, v in (("Car", car), ("Pedestrian", ped), ("Cyclist", cyc))}}


def make_run(runs: Path, name, split, aps, done=True):
    d = runs / name
    d.mkdir(parents=True)
    train = "train_core" if split == "dev" else "train"
    (d / "run.json").write_text(json.dumps({"splits": {"train": {"name": train}, "val": {"name": split}}}))
    (d / "last_eval.json").write_text(json.dumps({"epoch": 80, "results": ap_results(*aps)}))
    if done:
        (d / "DONE").write_text("80 epochs\n")


def test_collect_and_merge_runs_with_seed_means(tmp_path):
    runs = tmp_path / "runs"
    make_run(runs, "B1-pp-p0-core-s0", "dev", (70.0, 40.0, 50.0))
    make_run(runs, "B1-pp-p0-core-s1", "dev", (72.0, 42.0, 54.0))
    make_run(runs, "B1-pp-p1-core-s0", "dev", (74.0, 45.0, 55.0), done=False)
    make_run(runs, "B2-pp-b2-train-s0", "val", (78.0, 50.0, 62.0))
    (runs / "pointpillars_v2_drop").mkdir()                              # older runs are not registered
    collected = registry.collect(runs)
    assert [r["run"] for r in collected] == ["B1-pp-p0-core-s0", "B1-pp-p0-core-s1", "B1-pp-p1-core-s0",
                                             "B2-pp-b2-train-s0"]
    exp = tmp_path / "exp"
    exp.mkdir()
    with (exp / "registry.csv").open("w") as f:                         # existing notes survive a merge
        f.write(",".join(registry.REGISTRY_FIELDS) + "\n" + "B1-pp-p0-core-s0" + "," * 12 + "baseline\n")
    rows = {r["run"]: r for r in registry.merge_runs(collected, exp / "registry.csv")}
    assert rows["B1-pp-p0-core-s0"]["notes"] == "baseline" and rows["B1-pp-p0-core-s0"]["dev_ped"] == "40.00"
    assert rows["B1-pp-p1-core-s0"]["status"] == "evaluated"
    assert rows["B2-pp-b2-train-s0"]["dev_map"] == "" and "val AP 78.00 / 50.00 / 62.00" in rows["B2-pp-b2-train-s0"]["notes"]
    summary = registry.arm_summary(list(rows.values()))
    assert "| B1-pp-p0 (train_core) | 2 | 71.00 ± 1.41 | 41.00 ± 1.41 | 52.00 ± 2.83 | 54.66 ± 1.89 |" in summary
    assert "p1" not in summary                                           # unfinished runs are left out


def test_val_ledger_merge_is_idempotent(tmp_path):
    ledger_dir = tmp_path / "val_ledger"
    ledger_dir.mkdir()
    entry = {"utc": "2026-12-05T20:00:00+00:00", "what": "evaluate", "reason": "final model F1",
             "argv": ["--split", "val"], "lidar_checkpoint": "pointpillars_v2_drop/pointpillars.pth",
             "fusion_checkpoint": "fusion_v2d/fusion_head.pth"}
    (ledger_dir / "20261205T200000Z_evaluate.json").write_text(json.dumps(entry))
    ledger = tmp_path / "val_ledger.csv"
    assert registry.merge_ledger(ledger_dir, ledger) == 1
    assert registry.merge_ledger(ledger_dir, ledger) == 0
    rows = list(csv.DictReader(ledger.open()))
    assert rows[0]["run"] == "pointpillars_v2_drop + fusion_v2d" and rows[0]["reason"] == "final model F1"
