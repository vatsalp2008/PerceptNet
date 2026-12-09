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

A decision made outside the dev selection changes a recorded policy, with its reason:

    python scripts/set_fusion_policy.py --checkpoint <head> --set Cyclist=passthrough --reason "..."
    python scripts/set_fusion_policy.py --checkpoint <head> --tracker-input Pedestrian=plain --reason "..."

``--set`` replaces classes of the policy (``class_policy_source`` keeps the report and lists the
changes); ``--tracker-input`` records what each class's tracker takes (``detections`` or
``plain``, :meth:`PerceptNet.tracker_detections`) as ``tracker_input`` and
``tracker_input_source``.
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
from pathlib import Path

import torch

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.models.perceptnet import POLICY_PRESETS, parse_class_policy, parse_tracker_input  # noqa: E402
from perceptnet.weights import file_sha256  # noqa: E402


def policy_from_report(report: dict) -> dict:
    """``class_policy`` as ``configs/fusion.yaml`` writes it, from a selection report's choices."""
    return {c: (dict(POLICY_PRESETS[n]) if isinstance(POLICY_PRESETS[n], dict) else POLICY_PRESETS[n])
            for c, n in report["chosen"].items()}


def preset(name: str):
    """A ``class_policy`` entry from a preset's name."""
    if name not in POLICY_PRESETS:
        raise SystemExit(f"unknown preset {name!r}; one of {list(POLICY_PRESETS)}")
    v = POLICY_PRESETS[name]
    return dict(v) if isinstance(v, dict) else v


def pairs(items) -> dict:
    out = dict(item.split("=", 1) for item in items or [])
    if len(out) != len(items or []):
        raise SystemExit(f"expected CLASS=VALUE pairs, got {items}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policy", default=None,
                   help="report JSON of scripts/select_fusion_policy.py (else the recorded policy is changed)")
    p.add_argument("--checkpoint", required=True, nargs="+", help="fusion_head.pth files to record it in")
    p.add_argument("--set", nargs="+", default=None, metavar="CLASS=PRESET",
                   help="replace these classes of the policy: a decision outside the dev selection (needs --reason)")
    p.add_argument("--tracker-input", nargs="+", default=None, metavar="CLASS=SOURCE",
                   help="what each class's tracker takes: detections or plain (needs --reason)")
    p.add_argument("--reason", default=None, help="why --set / --tracker-input; recorded with them")
    args = p.parse_args(argv)
    if not (args.policy or args.set or args.tracker_input):
        raise SystemExit("nothing to record: give --policy, --set or --tracker-input")
    if (args.set or args.tracker_input) and not args.reason:
        raise SystemExit("--set and --tracker-input record a decision: give its --reason")
    changes = {c: preset(n) for c, n in pairs(args.set).items()}
    tracker_input = pairs(args.tracker_input) if args.tracker_input else None
    if tracker_input:
        parse_tracker_input(tracker_input, list(tracker_input))      # valid sources, or an error now
    today = datetime.date.today().isoformat()
    report = source = None
    if args.policy:
        report_path = Path(args.policy)
        report = json.loads(report_path.read_text())
        source = {"report": report_path.name, "sha256": file_sha256(report_path),
                  "chosen_on": [Path(s).name for s in report.get("seeds", [])]}
    for path in map(Path, args.checkpoint):
        ckpt = torch.load(path, map_location="cpu", weights_only=False)
        if not isinstance(ckpt, dict) or "model" not in ckpt:
            raise SystemExit(f"{path}: not a training checkpoint with metadata")
        extra = ckpt.setdefault("extra", {})
        if report is not None:
            extra.update({"class_policy": policy_from_report(report), "no_camera": report["no_camera"],
                          "class_policy_source": dict(source)})
        if changes:
            if extra.get("class_policy") is None:
                raise SystemExit(f"{path}: no recorded policy to change; give --policy")
            extra["class_policy"] = {**extra["class_policy"], **changes}
            src = dict(extra.get("class_policy_source") or {})
            src["changes"] = list(src.get("changes", [])) + [{"set": args.set, "reason": args.reason, "date": today}]
            extra["class_policy_source"] = src
        if extra.get("class_policy") is not None:
            parse_class_policy(extra["class_policy"], list(extra["class_policy"]))   # still valid
        if tracker_input is not None:
            extra["tracker_input"] = tracker_input
            extra["tracker_input_source"] = {"reason": args.reason, "date": today}
        tmp = path.with_suffix(path.suffix + ".tmp")
        torch.save(ckpt, tmp)
        os.replace(tmp, path)                                    # atomic: never a half-written head
        print(f"{path.parent.name}/{path.name}: class_policy {extra.get('class_policy')}, "
              f"no_camera {extra.get('no_camera')}, tracker_input {extra.get('tracker_input')}")


if __name__ == "__main__":
    main()
