#!/usr/bin/env python
"""Keep experiments/registry.csv and experiments/val_ledger.csv up to date (ADR-009).

    python scripts/registry.py collect --runs $RUNS     # on the cluster: summarize the run folders
    cluster/explorer/fetch.sh                            # brings outputs/registry and outputs/val_ledger back
    python scripts/registry.py merge                     # locally: update experiments/*.csv, print arm means

``collect`` reads every run folder named ``<phase>-<model>-<recipe>-<split>-s<seed>`` (its
``run.json`` manifest, ``last_eval.json`` and ``DONE``) and writes outputs/registry/runs.json.
``merge`` upserts those runs into experiments/registry.csv (keeping its notes column), appends
new val-use records from outputs/val_ledger/ to experiments/val_ledger.csv, and prints each
arm's mean and standard deviation over seeds, the numbers the decision rules use.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import re
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
RUN_NAME = re.compile(r"^(?P<phase>[A-Z]+\d*)-(?P<model>[a-z0-9]+)-(?P<recipe>[a-z0-9_]+)-(?P<split>[a-z_]+)"
                      r"-s(?P<seed>\d+)$")
CLASSES = ("Car", "Pedestrian", "Cyclist")
REGISTRY_FIELDS = ["run", "phase", "model", "recipe", "train_split", "eval_split", "seed", "status",
                   "dev_car", "dev_ped", "dev_cyc", "dev_map", "notes"]
LEDGER_FIELDS = ["date", "model", "run", "reason", "command"]


def moderate(results: dict) -> dict:
    aps = {c: results["3d"][c]["moderate"]["R40"] for c in CLASSES if c in results.get("3d", {})}
    return {**aps, "mAP": sum(aps.values()) / len(aps)} if aps else {}


def collect(runs: Path) -> list:
    """One summary per run folder that follows the naming scheme."""
    out = []
    for d in sorted(p for p in runs.iterdir() if p.is_dir() and RUN_NAME.match(p.name)):
        m = RUN_NAME.match(d.name).groupdict()
        manifest = json.loads((d / "run.json").read_text()) if (d / "run.json").exists() else {}
        last = json.loads((d / "last_eval.json").read_text()) if (d / "last_eval.json").exists() else None
        splits = manifest.get("splits", {})
        out.append({"run": d.name, **m, "train_split": splits.get("train", {}).get("name"),
                    "eval_split": splits.get("val", {}).get("name"),
                    "status": "done" if (d / "DONE").exists() else ("evaluated" if last else "running"),
                    "epoch": last and last.get("epoch"), "ap": moderate(last["results"]) if last else {},
                    "code": manifest.get("code")})
    return out


def _read(path: Path, fields) -> list:
    if not path.exists():
        return []
    with path.open() as f:
        return [dict(r) for r in csv.DictReader(f)]


def _write(path: Path, fields, rows) -> None:
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def merge_runs(runs: list, registry: Path) -> list:
    rows = {r["run"]: r for r in _read(registry, REGISTRY_FIELDS)}
    for r in runs:
        ap = r["ap"]
        on_dev = r.get("eval_split") == "dev"
        row = rows.get(r["run"], {"notes": ""})
        row.update({"run": r["run"], "phase": r["phase"], "model": r["model"], "recipe": r["recipe"],
                    "train_split": r.get("train_split") or "", "eval_split": r.get("eval_split") or "",
                    "seed": r["seed"], "status": r["status"],
                    **{k: f"{ap[c]:.2f}" if on_dev and c in ap else "" for k, c in
                       (("dev_car", "Car"), ("dev_ped", "Pedestrian"), ("dev_cyc", "Cyclist"), ("dev_map", "mAP"))}})
        if not on_dev and ap and "val AP" not in row["notes"]:      # a logged diagnostic on val
            row["notes"] = (row["notes"] + "; " if row["notes"] else "") + \
                "val AP " + " / ".join(f"{ap[c]:.2f}" for c in CLASSES if c in ap)
        rows[r["run"]] = row
    merged = sorted(rows.values(), key=lambda r: r["run"])
    _write(registry, REGISTRY_FIELDS, merged)
    return merged


def merge_ledger(ledger_dir: Path, ledger: Path) -> int:
    rows = _read(ledger, LEDGER_FIELDS)
    seen = {(r["date"], r["command"]) for r in rows}
    added = 0
    for f in sorted(ledger_dir.glob("*.json")) if ledger_dir.exists() else []:
        e = json.loads(f.read_text())
        ckpts = [e.get(k) for k in ("lidar_checkpoint", "fusion_checkpoint") if e.get(k)] or \
            [e[k] for k in ("camera_weights",) if e.get(k)]            # the camera's own 2D evaluation
        row = {"date": e["utc"], "model": " + ".join(ckpts), "run": " + ".join(Path(c).parent.name for c in ckpts),
               "reason": e["reason"], "command": " ".join([e["what"], *map(str, e.get("argv", []))])}
        if (row["date"], row["command"]) not in seen:
            rows.append(row)
            seen.add((row["date"], row["command"]))
            added += 1
    _write(ledger, LEDGER_FIELDS, sorted(rows, key=lambda r: r["date"]))
    return added


def arm_summary(rows: list) -> str:
    """Mean ± SD over seeds of each arm's dev AP (finished runs only)."""
    arms = {}
    for r in rows:
        if r["status"] == "done" and r["dev_map"]:
            arms.setdefault((r["phase"], r["model"], r["recipe"], r["train_split"]), []).append(r)
    lines = ["| Arm | Seeds | Car | Pedestrian | Cyclist | mAP |", "|---|---|---|---|---|---|"]
    for (phase, model, recipe, split), rs in sorted(arms.items()):
        cells = []
        for k in ("dev_car", "dev_ped", "dev_cyc", "dev_map"):
            v = [float(r[k]) for r in rs]
            cells.append(f"{statistics.mean(v):.2f} ± {statistics.stdev(v):.2f}" if len(v) > 1 else f"{v[0]:.2f}")
        lines.append(f"| {phase}-{model}-{recipe} ({split}) | {len(rs)} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("collect", help="summarize run folders (cluster)")
    c.add_argument("--runs", default=os.environ.get("RUNS"), required=os.environ.get("RUNS") is None)
    c.add_argument("--out", default=str(REPO / "outputs" / "registry" / "runs.json"))
    m = sub.add_parser("merge", help="update experiments/*.csv (local)")
    m.add_argument("--runs-json", default=str(REPO / "outputs" / "registry" / "runs.json"))
    m.add_argument("--ledger-dir", default=str(REPO / "outputs" / "val_ledger"))
    m.add_argument("--experiments", default=str(REPO / "experiments"))
    args = p.parse_args(argv)
    if args.cmd == "collect":
        runs = collect(Path(args.runs))
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out).write_text(json.dumps(runs, indent=2) + "\n")
        print(f"{len(runs)} runs -> {args.out}")
        return
    exp = Path(args.experiments)
    runs = json.loads(Path(args.runs_json).read_text()) if Path(args.runs_json).exists() else []
    rows = merge_runs(runs, exp / "registry.csv")
    added = merge_ledger(Path(args.ledger_dir), exp / "val_ledger.csv")
    print(f"registry: {len(rows)} runs; val ledger: {added} new entries")
    print(arm_summary(rows))


if __name__ == "__main__":
    main()
