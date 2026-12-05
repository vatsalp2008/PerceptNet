"""The released weights (``make weights``) load into the full model and reproduce recorded outputs.

    pytest -m release tests/test_release.py                       # check
    PERCEPTNET_WRITE_GOLDEN=1 pytest -m release tests/test_release.py   # record (new release only)

Runs the LiDAR-only and the fusion model built from the files in checkpoints/ (the fusion head
finds its camera weights by hash) on the two fixture frames on the CPU, and compares the top
detections with tests/fixtures/release_golden_v1.json: a corrupted or mismatched asset, or a code
change that alters what the released models output, fails here. The fixture is synthetic, so the
scores are low; what matters is that they are reproduced. CI runs this on every release, weekly
and on demand (.github/workflows/release-smoke.yml).
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from perceptnet import weights

pytestmark = pytest.mark.release

REPO = Path(__file__).resolve().parent.parent
FIXTURE = Path(__file__).parent / "fixtures" / "mini_kitti"
GOLDEN = Path(__file__).parent / "fixtures" / "release_golden_v1.json"
TOP = 10                          # detections compared per frame and modality
CENTER_TOL, BOX_TOL, SCORE_TOL = 0.02, 2e-3, 2e-3


@pytest.fixture(scope="module")
def released():
    manifest = weights.load_manifest()
    paths = {name: weights.local_path(name, REPO, manifest) for name in manifest["weights"]}
    missing = [str(p.relative_to(REPO)) for p in paths.values() if not p.exists()]
    if missing:
        pytest.skip(f"released weights not downloaded ({', '.join(missing)}): run `make weights`")
    return manifest, paths


def test_downloaded_files_are_the_released_ones(released):
    manifest, paths = released
    for name, path in paths.items():
        assert weights.file_sha256(path) == manifest["weights"][name]["sha256"], f"{path} is not the released {name}"


def detections(released):
    from perceptnet.data.kitti_dataset import KITTIDataset
    from perceptnet.models.builder import build_perceptnet

    _, paths = released
    lcfg = yaml.safe_load((REPO / "configs" / "kitti_pointpillars.yaml").read_text())
    fcfg = yaml.safe_load((REPO / "configs" / "fusion.yaml").read_text())
    model = build_perceptnet(lcfg, fcfg, paths["pointpillars"], paths["fusion_head"], device="cpu")
    assert Path(model.camera.yolo.ckpt_path).resolve() == paths["camera"].resolve()   # found by hash
    data = KITTIDataset(FIXTURE, "training", classes=tuple(lcfg["dataset"]["classes"]), load_image=True)
    out = {}
    for i in range(len(data)):
        s = data[i]
        with torch.no_grad():
            runs = {"lidar_only": model.predict(s["points"], modality="lidar_only"),
                    "fusion": model.predict(s["points"], s["image"], s["calib"], modality="fusion",
                                            image_shape=s["image_shape"])}
        for modality, det in runs.items():
            order = torch.argsort(det["scores"], descending=True)[:TOP]
            out[f"{s['frame_id']}/{modality}"] = [
                {"label": int(det["labels"][j]), "score": round(float(det["scores"][j]), 5),
                 "box": [round(float(v), 5) for v in det["boxes"][j]]} for j in order]
    return out


def test_released_models_reproduce_the_recorded_detections(released):
    got = detections(released)
    if os.environ.get("PERCEPTNET_WRITE_GOLDEN"):
        GOLDEN.write_text(json.dumps({"release": released[0]["release"], "detections": got}, indent=1) + "\n")
        pytest.skip(f"wrote {GOLDEN.name}")
    golden = json.loads(GOLDEN.read_text())
    assert golden["release"] == released[0]["release"], "golden outputs belong to another release"
    for key, expected in golden["detections"].items():
        found = got[key]
        for e in expected:                    # matched by class and center: equal scores may swap order
            near = [d for d in found if d["label"] == e["label"]
                    and np.linalg.norm(np.subtract(d["box"][:3], e["box"][:3])) < CENTER_TOL]
            assert near, f"{key}: lost the detection {e}"
            d = min(near, key=lambda d: abs(d["score"] - e["score"]))
            assert abs(d["score"] - e["score"]) < SCORE_TOL, f"{key}: score {d['score']} != {e['score']}"
            assert np.allclose(d["box"], e["box"], atol=BOX_TOL), f"{key}: box {d['box']} != {e['box']}"
