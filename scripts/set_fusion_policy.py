#!/usr/bin/env python
"""Record a per-class fusion policy, chosen on dev, in fusion heads' checkpoints (plan A3).

    python scripts/set_fusion_policy.py --policy <policy.json> --checkpoint <run>/fusion_head.pth [...]

``--policy`` is the report of ``scripts/select_fusion_policy.py``: per class a score source and a
box source, or passthrough, and the mode without an image. A policy is chosen for one recipe of
head, on dev (ADR-009), so it travels with the heads of that recipe: the dev heads it was chosen
on and the final head trained the same way on the full train split. ``build_perceptnet`` applies
it unless ``configs/fusion.yaml`` names another, and heads without one (v1.0.0's) keep the plain
scoring. The weights are untouched: the checkpoint's metadata gains ``class_policy``,
``no_camera`` and ``class_policy_source`` (the report's name and SHA-256, and the heads it was
chosen on).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.models.perceptnet import POLICY_PRESETS, parse_class_policy  # noqa: E402
from perceptnet.weights import file_sha256  # noqa: E402


def policy_from_report(report: dict) -> dict:
    """``class_policy`` as ``configs/fusion.yaml`` writes it, from a selection report's choices."""
    return {c: (dict(POLICY_PRESETS[n]) if isinstance(POLICY_PRESETS[n], dict) else POLICY_PRESETS[n])
            for c, n in report["chosen"].items()}


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policy", required=True, help="report JSON of scripts/select_fusion_policy.py")
    p.add_argument("--checkpoint", required=True, nargs="+", help="fusion_head.pth files to record it in")
    args = p.parse_args(argv)
    report_path = Path(args.policy)
    report = json.loads(report_path.read_text())
    policy = policy_from_report(report)
    parse_class_policy(policy, list(policy))                     # a valid policy, or an error now
    source = {"report": report_path.name, "sha256": file_sha256(report_path),
              "chosen_on": [Path(s).name for s in report.get("seeds", [])]}
    for path in map(Path, args.checkpoint):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model" not in ckpt:
            raise SystemExit(f"{path}: not a training checkpoint with metadata")
        extra = ckpt.setdefault("extra", {})
        extra.update({"class_policy": policy, "no_camera": report["no_camera"], "class_policy_source": source})
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(ckpt, tmp)
        os.replace(tmp, path)                                    # atomic: never a half-written head
        print(f"{path.parent.name}/{path.name}: class_policy {policy}, no_camera {report['no_camera']}")


if __name__ == "__main__":
    main()
