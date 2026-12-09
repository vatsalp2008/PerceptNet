#!/usr/bin/env python
"""Package the final checkpoints as release assets: weights, SHA256SUMS and the manifest (ADR-011).

    python scripts/prepare_release.py --version v1.0.0 \\
        --lidar runs/pointpillars_v2_drop/pointpillars.pth \\
        --fusion runs/fusion_v2d/fusion_head.pth \\
        --camera runs/camera/kitti_yolov8m/weights/best.pt \\
        [--forbid <string> ...] [--write-manifest]

For each model it keeps only the weights (no optimizer state), embeds the training config,
the release name and the model's measured val AP (results/), and replaces every machine path
with names and hashes: the fusion head records the released camera file's name and SHA-256
and a digest of the LiDAR weights it was trained on, so ``build_perceptnet`` finds and checks
them anywhere (``perceptnet/models/builder.py``). The YOLO checkpoint keeps Ultralytics'
format, with the paths in its training arguments reduced to file names.

The script fails if any output still contains an absolute path or a --forbid string (the
user names on the machines involved are added automatically), and checks that every packaged
model loads and holds exactly the source weights. Outputs go to outputs/release/<version>/;
--write-manifest also updates perceptnet/weights_manifest.json for ``make weights``.
"""

from __future__ import annotations

import argparse
import getpass
import json
import os
import re
import shutil
import sys
from pathlib import Path, PurePosixPath, PureWindowsPath

import torch
import yaml

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from perceptnet import weights as released  # noqa: E402
from perceptnet.models.builder import state_dict_digest  # noqa: E402

FORMAT = "perceptnet-weights/1"
LOCAL = {"pointpillars": "checkpoints/pointpillars/pointpillars.pth",
         "fusion_head": "checkpoints/fusion/fusion_head.pth",
         "camera": "checkpoints/camera/yolov8m_kitti.pt"}
LICENSE_KITTI = "CC BY-NC-SA 3.0 (trained on KITTI; non-commercial)"
LICENSE_CAMERA = "AGPL-3.0 (fine-tuned from Ultralytics YOLOv8m) and CC BY-NC-SA 3.0 (KITTI); non-commercial"
ABSOLUTE = re.compile(rb"(/scratch/|/home/|/Users/|/private/|/work/|/mnt/|[A-Za-z]:\\(Users|home)\\)")


def github_repo() -> str:
    m = re.search(r"github\.com/([\w.-]+/[\w.-]+)", (REPO / "pyproject.toml").read_text())
    return m.group(1) if m else ""


def moderate_ap(results: dict, modality: str, metric: str = "3d") -> dict:
    """Moderate R40 AP per class and their mean, from an evaluate.py JSON."""
    r = results["results"][modality][metric]
    aps = {c: round(r[c]["moderate"]["R40"], 2) for c in r}
    return {**aps, "mAP": round(sum(aps.values()) / len(aps), 2)}


def scrub_value(value):
    """Absolute paths reduced to their file name, recursively (YOLO training arguments)."""
    if isinstance(value, dict):
        return {k: scrub_value(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return type(value)(scrub_value(v) for v in value)
    if isinstance(value, str) and value.startswith("/"):
        return PurePosixPath(value).name
    if isinstance(value, str) and re.match(r"^[A-Za-z]:\\", value):
        return PureWindowsPath(value).name
    return value


def leaks(path: Path, forbidden) -> list:
    """Absolute paths or forbidden strings in a file's bytes (torch archives store their pickle
    uncompressed, so this sees every string the checkpoint holds)."""
    data = path.read_bytes()
    found = sorted({m.group(0).decode(errors="replace") for m in ABSOLUTE.finditer(data)})
    return found + [s for s in forbidden if s and s.encode() in data]


def package_lidar(src: Path, config: dict, val: dict, version: str, out: Path) -> dict:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
    extra = {"format": FORMAT, "kind": "pointpillars", "release": version, "config": config,
             "val_ap_3d_moderate_r40": val, "weights_digest": state_dict_digest(state)}
    torch.save({"model": state, "extra": extra}, out)
    return state


def package_camera(src: Path, out: Path) -> None:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    for key in ("optimizer", "ema", "updates", "best_fitness"):
        ckpt[key] = None
    ckpt["train_args"] = scrub_value(ckpt.get("train_args") or {})
    model = ckpt["model"]
    for attr in ("args", "pt_path", "yaml_file"):
        if hasattr(model, attr):
            setattr(model, attr, scrub_value(getattr(model, attr)))
    if isinstance(getattr(model, "yaml", None), dict):
        model.yaml = scrub_value(model.yaml)
    torch.save(ckpt, out)


def package_fusion(src: Path, config: dict, val: dict, version: str, out: Path, camera_file: Path,
                   lidar_state: dict) -> dict:
    ckpt = torch.load(src, map_location="cpu", weights_only=False)
    meta = dict(ckpt.get("extra", {}))
    if not meta.get("camera", True):
        raise SystemExit(f"{src} was trained without the camera: not a release fusion head")
    meta.update({
        "format": FORMAT, "kind": "fusion_head", "release": version, "config": config,
        "camera_weights": Path(LOCAL["camera"]).name, "camera_weights_sha256": released.file_sha256(camera_file),
        "lidar_checkpoint": Path(LOCAL["pointpillars"]).name, "lidar_weights_digest": state_dict_digest(lidar_state),
        "val_ap_3d_moderate_r40": val,
    })
    for key in ("camera_weights_path", "lidar_checkpoint_path"):
        meta.pop(key, None)
    torch.save({"model": ckpt["model"], "epoch": ckpt.get("epoch"), "step": ckpt.get("step"), "extra": meta}, out)
    return ckpt["model"]


def same_state(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(torch.equal(a[k], b[k]) for k in a)


def check_loads(files: dict, lidar_cfg: dict, fusion_cfg: dict, sources: dict) -> None:
    """Every packaged model loads the way the pipeline loads it and holds the source weights."""
    from perceptnet.models.builder import build_fusion_head, build_lidar

    lidar = build_lidar(lidar_cfg, files["pointpillars"])
    assert same_state(lidar.state_dict(), sources["pointpillars"]), "PointPillars weights changed"
    ckpt = torch.load(files["fusion_head"], map_location="cpu", weights_only=False)
    head = build_fusion_head(fusion_cfg, lidar.backbone.out_channels, ckpt["extra"]["image_channels"])
    head.load_state_dict(ckpt["model"])
    assert same_state(head.state_dict(), sources["fusion_head"]), "fusion head weights changed"
    assert ckpt["extra"]["lidar_weights_digest"] == state_dict_digest(lidar.state_dict())
    src_extra = torch.load(sources["fusion_file"], map_location="cpu", weights_only=False).get("extra", {})
    for key in ("class_policy", "no_camera", "tracker_input"):      # how the head is used travels with it
        assert ckpt["extra"].get(key) == src_extra.get(key), f"fusion head {key} changed"
    src = torch.load(sources["camera_file"], map_location="cpu", weights_only=False)["model"].state_dict()
    out = torch.load(files["camera"], map_location="cpu", weights_only=False)["model"].state_dict()
    assert same_state(src, out), "camera weights changed"


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--version", required=True, help="release tag, e.g. v1.0.0")
    p.add_argument("--lidar", required=True, help="PointPillars weights (pointpillars.pth of the final run)")
    p.add_argument("--fusion", required=True, help="fusion head (fusion_head.pth of the final run)")
    p.add_argument("--camera", required=True, help="YOLOv8m KITTI weights the fusion head was trained with")
    p.add_argument("--lidar-config", help="the LiDAR run's config.yaml (default: next to --lidar)")
    p.add_argument("--fusion-config", help="the fusion run's config.yaml (default: next to --fusion)")
    p.add_argument("--val", default=str(REPO / "results" / "eval" / "val.json"), help="val AP of these models")
    p.add_argument("--github-repo", default=github_repo(), help="owner/name hosting the release (default: "
                   "pyproject.toml's Homepage)")
    p.add_argument("--out", help="output directory (default: outputs/release/<version>)")
    p.add_argument("--forbid", nargs="*", default=[], help="strings no asset may contain (user names, hosts)")
    p.add_argument("--write-manifest", action="store_true", help="also update perceptnet/weights_manifest.json")
    args = p.parse_args(argv)

    out = Path(args.out or REPO / "outputs" / "release" / args.version)
    out.mkdir(parents=True, exist_ok=True)
    lidar_src, fusion_src, camera_src = Path(args.lidar), Path(args.fusion), Path(args.camera)
    lidar_cfg = yaml.safe_load(Path(args.lidar_config or lidar_src.with_name("config.yaml")).read_text())
    fusion_cfg = yaml.safe_load(Path(args.fusion_config or fusion_src.with_name("config.yaml")).read_text())
    for cfg in (lidar_cfg, fusion_cfg):                        # training-run bookkeeping, not model settings
        cfg.get("train", {}).pop("checkpoint_dir", None)
    val = json.loads(Path(args.val).read_text())

    v = args.version
    files = {"pointpillars": out / f"pointpillars_{v}.pth", "fusion_head": out / f"fusion_head_{v}.pth",
             "camera": out / f"yolov8m_kitti_{v}.pt"}
    lidar_state = package_lidar(lidar_src, lidar_cfg, moderate_ap(val, "lidar_only"), v, files["pointpillars"])
    package_camera(camera_src, files["camera"])
    fusion_state = package_fusion(fusion_src, fusion_cfg, moderate_ap(val, "fusion"), v, files["fusion_head"],
                                  files["camera"], lidar_state)
    check_loads(files, lidar_cfg, fusion_cfg,
                {"pointpillars": lidar_state, "fusion_head": fusion_state, "camera_file": camera_src,
                 "fusion_file": fusion_src})

    forbidden = sorted({getpass.getuser(), os.environ.get("USER", ""), *args.forbid} - {""})
    problems = {f.name: found for f in files.values() if (found := leaks(f, forbidden))}
    if problems:
        for f in files.values():
            f.unlink()
        raise SystemExit(f"assets would leak machine details, removed them: {problems}")

    licenses = {"pointpillars": LICENSE_KITTI, "fusion_head": LICENSE_KITTI, "camera": LICENSE_CAMERA}
    descriptions = {"pointpillars": "PointPillars LiDAR detector (KITTI train split, spec settings)",
                    "fusion_head": "ROI fusion head (camera + LiDAR second stage; its policy and tracker input)",
                    "camera": "YOLOv8m fine-tuned on KITTI (camera branch of the fusion model)"}
    manifest = {"format": 1, "release": v,
                "base_url": f"https://github.com/{args.github_repo}/releases/download/{v}",
                "weights": {name: {"file": f.name, "path": LOCAL[name], "size": f.stat().st_size,
                                   "sha256": released.file_sha256(f), "license": licenses[name],
                                   "description": descriptions[name]}
                            for name, f in files.items()}}
    (out / "SHA256SUMS").write_text("".join(f"{e['sha256']}  {e['file']}\n" for e in manifest["weights"].values()))
    (out / "weights_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    card = REPO / "docs" / "MODEL_CARD.md"
    if card.exists():
        shutil.copy(card, out / "MODEL_CARD.md")
    if args.write_manifest:
        released.MANIFEST.write_text(json.dumps(manifest, indent=2) + "\n")
    for name, e in manifest["weights"].items():
        print(f"{e['file']:28s} {e['size'] / 1e6:7.1f} MB  sha256 {e['sha256'][:16]}...  -> {e['path']}")
    print(f"wrote {out} (no absolute paths or {len(forbidden)} forbidden strings found; weights unchanged)")


if __name__ == "__main__":
    main()
