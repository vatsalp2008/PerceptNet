#!/usr/bin/env python
"""Verdict on a soak run (scripts/soak.py): did the node's per-scan code stay healthy for hours?

    python scripts/soak_report.py outputs/soak/run.csv [--json out.json]

Checks, each pass or fail:

* **finished:** the run wrote its ``.done`` file (no crash) and covered at least 95% of its hours;
* **latency steady:** the last hour's p99 (median of its per-minute p99s) within 10% of the first
  hour's, the first 5 minutes left out (warm-up);
* **memory:** resident memory grows less than 50 MB per hour (least-squares slope after the first
  10 minutes), and PyTorch's reserved GPU memory less than 50 MB per hour;
* **state bounded:** the most live tracks and publisher entries in the last hour at most 5 above
  the first hour's (drives repeat every few minutes, so each hour sees all of them);
* **restarts:** tracking restarted exactly once at every drive boundary (each drive replays from
  the same start stamp, so time jumps back) and never inside a drive.
"""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np


def load(path: Path) -> dict:
    with path.open() as fh:
        rows = list(csv.DictReader(fh))
    cols = {k: np.array([float(r[k]) for r in rows]) for k in (rows[0] if rows else [])}
    meta = json.loads(path.with_suffix(".json").read_text()) if path.with_suffix(".json").exists() else {}
    done = path.with_suffix(".done")
    return {"cols": cols, "meta": meta, "done": json.loads(done.read_text()) if done.exists() else None}


def slope_per_hour(minutes: np.ndarray, values: np.ndarray) -> float:
    if len(minutes) < 2:
        return 0.0
    return float(np.polyfit(minutes / 60.0, values, 1)[0])


def verdict(run: dict) -> dict:
    c, done, meta = run["cols"], run["done"], run["meta"]
    if not c or not len(c.get("minute", [])):
        return {"pass": False, "checks": {"finished": {"pass": False, "detail": "no rows"}}}
    m = c["minute"]
    hours = float(meta.get("hours", m.max() / 60.0))
    checks = {}
    checks["finished"] = {"pass": bool(done is not None and m.max() >= 0.95 * hours * 60),
                          "detail": f"{int(m.max())} of {hours * 60:.0f} minutes, "
                                    f"{'done file present' if done else 'no done file (crashed or still running)'}"}
    first = (m > 5) & (m <= 60)
    if not first.any():
        first = m <= 60
    last = m > m.max() - 60
    p99_first, p99_last = float(np.median(c["ms_p99"][first])), float(np.median(c["ms_p99"][last]))
    checks["latency steady"] = {"pass": bool(p99_last <= 1.10 * p99_first),
                                "detail": f"p99 first hour {p99_first:.1f} ms, last hour {p99_last:.1f} ms "
                                          f"({100 * (p99_last / p99_first - 1):+.1f}%)"}
    late = m > 10
    if not late.any():                                   # a short run: use what there is
        late = m > 0
    rss = slope_per_hour(m[late], c["rss_mb"][late])
    gpu = slope_per_hour(m[late], c["gpu_reserved_mb"][late])
    checks["memory"] = {"pass": bool(rss < 50 and gpu < 50),
                        "detail": f"RSS {c['rss_mb'][late][0]:.0f} -> {c['rss_mb'][-1]:.0f} MB ({rss:+.1f} MB/h); "
                                  f"GPU reserved {gpu:+.1f} MB/h"}
    state = {k: (int(c[k][first | (m <= 60)].max()), int(c[k][last].max())) for k in ("live_tracks", "publisher_entries")}
    checks["state bounded"] = {"pass": all(b <= a + 5 for a, b in state.values()),
                               "detail": "; ".join(f"{k.replace('_', ' ')} max {a} first hour, {b} last hour"
                                                   for k, (a, b) in state.items())}
    if done is not None:
        want = int(done["drives_played"]) - 1
        got = int(done["resets"])
        checks["restarts"] = {"pass": got == want,
                              "detail": f"{got} restarts for {int(done['drives_played'])} drives played (want {want})"}
    else:
        checks["restarts"] = {"pass": False, "detail": "unknown: no done file"}
    return {"pass": all(v["pass"] for v in checks.values()), "checks": checks,
            "scans": int(c["scans"].sum()), "max_track_id": int(c["max_track_id"].max()), "meta": meta}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("csv")
    p.add_argument("--json", default=None)
    args = p.parse_args(argv)
    v = verdict(load(Path(args.csv)))
    meta = v.get("meta", {})
    print(f"soak {args.csv}: {meta.get('hours', '?')} h at {meta.get('rate', '?')} Hz on {meta.get('gpu') or meta.get('device')}"
          f", {v.get('scans', 0)} scans")
    print("| Check | Result | Detail |\n|---|---|---|")
    for name, ch in v["checks"].items():
        print(f"| {name} | {'pass' if ch['pass'] else 'FAIL'} | {ch['detail']} |")
    print(f"verdict: {'PASS' if v['pass'] else 'FAIL'}")
    if args.json:
        Path(args.json).write_text(json.dumps(v, indent=2, default=float) + "\n")


if __name__ == "__main__":
    main()
