#!/usr/bin/env python
"""Plot training curves from a run's ``metrics.jsonl`` (written by train_lidar / train_fusion).

    python scripts/plot_training.py checkpoints/pointpillars/metrics.jsonl --out outputs/plots/lidar.png

Top: losses per step (raw, faint, and a moving average). Bottom: validation AP
(Moderate, R40) per class over epochs, for every evaluation the run logged.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def smooth(y, k=25):
    y = np.asarray(y, dtype=float)
    if len(y) < k:
        return y
    return np.convolve(y, np.ones(k) / k, mode="valid")


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("metrics", nargs="+", help="metrics.jsonl file(s); several runs are overlaid")
    p.add_argument("--out", default="outputs/plots/training.png")
    p.add_argument("--metric", default="3d", choices=["3d", "bev"])
    args = p.parse_args(argv)

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax_loss, ax_ap) = plt.subplots(2, 1, figsize=(9, 8))
    for k_run, path in enumerate(args.metrics):
        ls = ("-", "--", ":", "-.")[k_run % 4]                # one line style per run
        recs = [json.loads(line) for line in Path(path).read_text().splitlines() if line.strip()]
        run = Path(path).parent.name
        train = [r for r in recs if r["type"] == "train"]
        evals = [r for r in recs if r["type"] == "eval"]
        steps = [r["step"] for r in train]
        for key, color in (("loss", "black"), ("cls_loss", "tab:red"), ("box_loss", "tab:blue"),
                           ("dir_loss", "tab:green")):
            if train and key in train[0]:
                y = [r[key] for r in train]
                ax_loss.plot(steps, y, color=color, alpha=0.15, lw=0.6, ls=ls)
                ys = smooth(y)
                ax_loss.plot(steps[len(steps) - len(ys):], ys, color=color, lw=1.4, ls=ls, label=f"{run}: {key}")
        for e in evals:
            if "results" not in e:                         # fusion logs one block per modality: plot the head's
                rows = e.get("rows", {})
                row = next((rows[m] for m in ("fusion", "fusion_no_camera", "lidar_only") if m in rows), {})
                e["results"] = row.get("results")
        evals = [e for e in evals if e.get("results")]
        if evals:
            classes = list(evals[0]["results"][args.metric])
            for c, color in zip(classes, ("tab:green", "tab:orange", "tab:blue")):
                ax_ap.plot([e["epoch"] for e in evals],
                           [e["results"][args.metric][c]["moderate"]["R40"] for e in evals],
                           marker="o", ls=ls, color=color, label=f"{run}: {c}")
            ax_ap.plot([e["epoch"] for e in evals],
                       [np.mean([e["results"][args.metric][c]["moderate"]["R40"] for c in classes]) for e in evals],
                       marker="s", ls=ls, color="black", label=f"{run}: mAP")
    ax_loss.set_xlabel("step")
    ax_loss.set_ylabel("loss")
    ax_loss.set_yscale("log")
    ax_loss.legend(fontsize=7, ncol=2)
    ax_loss.grid(alpha=0.3)
    ax_ap.set_xlabel("epoch")
    ax_ap.set_ylabel(f"{args.metric.upper()} AP, Moderate (R40)")
    ax_ap.legend(fontsize=7, ncol=2)
    ax_ap.grid(alpha=0.3)
    fig.tight_layout()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=130)
    print(f"saved {out}")


if __name__ == "__main__":
    main()
