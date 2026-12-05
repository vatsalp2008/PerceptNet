#!/usr/bin/env python
"""Convert OpenPCDet's KITTI PointPillars checkpoint to PerceptNet's module names (ADR-002).

    python scripts/convert_openpcdet_weights.py pointpillar_7728.pth \\
        configs/diagnostics/openpcdet_geometry.yaml outputs/openpcdet_pointpillars.pth
    python scripts/evaluate.py --lidar-config configs/diagnostics/openpcdet_geometry.yaml \\
        --lidar-checkpoint outputs/openpcdet_pointpillars.pth --modalities lidar_only

``pointpillar_7728.pth`` is the released model from OpenPCDet's model zoo (download it there).
It is read with ``weights_only=True``: tensors and plain containers only, never arbitrary
pickled objects. The converted weights must load *strictly* (every tensor mapped, every shape
matching) into the configuration given, which has to be OpenPCDet's geometry: its anchors are
placed differently from this repository's (Pedestrian and Cyclist anchor centres at z +0.265
instead of −0.6), so evaluating these weights with the spec's anchors would move every box.
This is how ADR-002 checks the whole pipeline against a reference result.

OpenPCDet layout -> ours:
  vfe.pfn_layers.0.{linear,norm}                   -> pfn.{linear,norm}
  backbone_2d.blocks.i.(1+3k) conv / (2+3k) BN     -> backbone.block{i+1}.(3k) / (1+3k)
                                                      (OpenPCDet's index 0 is a ZeroPad2d)
  backbone_2d.deblocks.i.{0,1}                     -> backbone.up{i+1}.{0,1}
  dense_head.conv_{cls,box,dir_cls}                -> head.conv_{cls,box,dir}
"""

from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet.models.lidar_branch import PointPillars  # noqa: E402
from perceptnet.training import build_pointpillars_config  # noqa: E402


def convert(state: dict) -> dict:
    """OpenPCDet ``model_state`` -> PerceptNet ``PointPillars`` state dict."""
    out = {}
    for k, v in state.items():
        m = re.match(r"vfe\.pfn_layers\.0\.(linear|norm)\.(.+)$", k)
        if m:
            out[f"pfn.{m[1]}.{m[2]}"] = v
            continue
        m = re.match(r"backbone_2d\.blocks\.(\d)\.(\d+)\.(.+)$", k)
        if m:
            i, j = int(m[1]), int(m[2])
            if j < 1:
                raise KeyError(f"unexpected parameter in OpenPCDet's ZeroPad2d slot: {k}")
            out[f"backbone.block{i + 1}.{j - 1}.{m[3]}"] = v
            continue
        m = re.match(r"backbone_2d\.deblocks\.(\d)\.(\d)\.(.+)$", k)
        if m:
            out[f"backbone.up{int(m[1]) + 1}.{m[2]}.{m[3]}"] = v
            continue
        m = re.match(r"dense_head\.conv_(cls|box|dir_cls)\.(.+)$", k)
        if m:
            out[f"head.conv_{'dir' if m[1] == 'dir_cls' else m[1]}.{m[2]}"] = v
            continue
        if k.startswith("dense_head.anchors") or k == "global_step":
            continue
        raise KeyError(f"unmapped OpenPCDet key {k}")
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("checkpoint", help="OpenPCDet pointpillar_7728.pth")
    p.add_argument("config", help="a config with OpenPCDet's geometry, e.g. configs/diagnostics/openpcdet_geometry.yaml")
    p.add_argument("out", help="converted PerceptNet weights")
    args = p.parse_args(argv)
    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    state = ckpt.get("model_state", ckpt)
    print(f"OpenPCDet checkpoint: {len(state)} tensors, epoch {ckpt.get('epoch')}, version {ckpt.get('version')}")
    ours = convert(state)
    cfg = build_pointpillars_config(yaml.safe_load(Path(args.config).read_text())["model"])
    model = PointPillars(cfg)
    model.load_state_dict(ours, strict=True)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), args.out)
    print(f"wrote {args.out}: {len(ours)} tensors, strict load OK, grid {cfg.grid_size}")


if __name__ == "__main__":
    main()
