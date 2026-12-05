"""Released weights (ADR-011): the manifest, verified downloads, and how a fusion head finds the
camera weights it was trained with. Offline: downloads go through a fake opener."""

import hashlib
import io
import warnings
from pathlib import Path

import pytest
import torch

from perceptnet import weights
from perceptnet.models.builder import CameraWeightsError, resolve_camera_weights, state_dict_digest

REPO = Path(__file__).resolve().parent.parent


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def manifest_for(files: dict) -> dict:
    """A manifest of in-memory files ``{name: (path in checkout, bytes)}``."""
    return {"format": 1, "release": "vTEST", "base_url": "https://example.invalid/vTEST",
            "weights": {name: {"file": f"{name}.bin", "path": path, "size": len(data), "sha256": sha(data)}
                        for name, (path, data) in files.items()}}


class Opener:
    """Fake ``urlopen``: serves ``content`` by file name and counts requests."""

    def __init__(self, content: dict):
        self.content, self.calls = content, []

    def __call__(self, address):
        self.calls.append(address)
        return io.BytesIO(self.content[address.rsplit("/", 1)[-1]])


def test_committed_manifest_is_complete_and_consistent():
    m = weights.load_manifest()
    assert set(m["weights"]) == {"pointpillars", "fusion_head", "camera"}
    assert m["base_url"].endswith("/releases/download/" + m["release"])
    for entry in m["weights"].values():
        assert len(entry["sha256"]) == 64 and entry["size"] > 0 and entry["license"]
        assert not Path(entry["path"]).is_absolute() and m["release"] in entry["file"]
    # the defaults every entry point uses are the paths `make weights` fills
    makefile = (REPO / "Makefile").read_text()
    assert m["weights"]["pointpillars"]["path"] in makefile and m["weights"]["fusion_head"]["path"] in makefile
    ros = (REPO / "configs" / "ros2.yaml").read_text()
    assert m["weights"]["pointpillars"]["path"] in ros and m["weights"]["fusion_head"]["path"] in ros


def test_fetch_verifies_and_is_idempotent(tmp_path):
    data = b"weights" * 1000
    m = manifest_for({"a": ("checkpoints/a.pth", data)})
    opener = Opener({"a.bin": data})
    assert weights.fetch("a", tmp_path, m, urlopen=opener) == "downloaded"
    assert (tmp_path / "checkpoints/a.pth").read_bytes() == data
    assert weights.fetch("a", tmp_path, m, urlopen=opener) == "present"            # second run: no download
    assert opener.calls == ["https://example.invalid/vTEST/a.bin"]
    assert list((tmp_path / "checkpoints").iterdir()) == [tmp_path / "checkpoints/a.pth"]   # no temp files


def test_corrupt_download_leaves_nothing_behind(tmp_path):
    m = manifest_for({"a": ("a.pth", b"the real file")})
    with pytest.raises(weights.WeightsError, match="expected"):
        weights.fetch("a", tmp_path, m, urlopen=Opener({"a.bin": b"a truncated fi"}))
    assert list(tmp_path.iterdir()) == []


def test_a_different_local_file_is_kept_unless_forced(tmp_path):
    data = b"released"
    m = manifest_for({"a": ("a.pth", data)})
    (tmp_path / "a.pth").write_bytes(b"my own fine-tune")
    with pytest.raises(weights.WeightsError, match="--force"):
        weights.fetch("a", tmp_path, m, urlopen=Opener({"a.bin": data}))
    assert (tmp_path / "a.pth").read_bytes() == b"my own fine-tune"
    assert weights.fetch("a", tmp_path, m, force=True, urlopen=Opener({"a.bin": data})) == "downloaded"
    assert (tmp_path / "a.pth").read_bytes() == data


def test_download_script_check_mode(tmp_path, monkeypatch, capsys):
    import importlib.util

    spec = importlib.util.spec_from_file_location("download_weights", REPO / "scripts" / "download_weights.py")
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    assert script.main(["--check", "--root", str(tmp_path)]) == 1                   # nothing there yet
    assert "missing" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        script.main(["no_such_model", "--root", str(tmp_path)])


def camera_file(tmp_path, name="yolov8m_kitti.pt", data=b"camera weights") -> Path:
    path = tmp_path / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(data)
    return path


def test_released_head_finds_its_camera_next_to_it(tmp_path):
    cam = camera_file(tmp_path / "ckpt")
    meta = {"camera_weights": cam.name, "camera_weights_sha256": sha(cam.read_bytes())}
    assert resolve_camera_weights(None, meta, tmp_path / "ckpt" / "fusion_head.pth") == str(cam)


def test_recorded_path_hint_must_match_the_hash(tmp_path):
    cam = camera_file(tmp_path / "run", "best.pt")
    meta = {"camera_weights": "best.pt", "camera_weights_sha256": sha(b"camera weights"),
            "camera_weights_path": str(cam)}
    assert resolve_camera_weights(None, meta) == str(cam)
    cam.write_bytes(b"retrained since")                                            # same path, other weights
    with pytest.raises(CameraWeightsError, match="exist but differ"):
        resolve_camera_weights(None, meta)


def test_missing_camera_weights_are_an_error_not_a_silent_fallback(tmp_path):
    meta = {"camera_weights": "yolov8m_kitti.pt", "camera_weights_sha256": "0" * 64}
    with pytest.raises(CameraWeightsError, match="make weights"):
        resolve_camera_weights(None, meta, tmp_path / "fusion_head.pth")
    with pytest.raises(CameraWeightsError, match="--camera-weights"):              # pre-1.0 head, path gone
        resolve_camera_weights(None, {"camera_weights": "/nonexistent/run/best.pt"})


def test_ultralytics_names_and_older_heads(tmp_path):
    assert resolve_camera_weights(None, {"camera_weights": "yolov8m.pt"}) == "yolov8m.pt"
    assert resolve_camera_weights(None, {"camera_weights": "yolov8m.pt", "camera_weights_sha256": "0" * 64}) \
        == "yolov8m.pt"                                                            # Ultralytics fetches it
    best = camera_file(tmp_path, "best.pt")
    assert resolve_camera_weights(None, {"camera_weights": str(best)}) == str(best)   # pre-1.0 absolute path
    assert resolve_camera_weights(None, {}) is None                                # no record: config's weights


def test_explicit_weights_win_but_warn_when_they_differ(tmp_path, monkeypatch):
    cam = camera_file(tmp_path)
    other = camera_file(tmp_path, "other.pt", b"other weights")
    meta = {"camera_weights": cam.name, "camera_weights_sha256": sha(cam.read_bytes())}
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert resolve_camera_weights(str(cam), meta) == str(cam)                  # the same file: silent
    with pytest.warns(UserWarning, match="not the ones"):
        assert resolve_camera_weights(str(other), meta) == str(other)
    monkeypatch.setenv("PERCEPTNET_CAMERA_WEIGHTS", str(cam))
    assert resolve_camera_weights(None, meta) == str(cam)


def test_state_dict_digest_ignores_packaging_but_not_values(tmp_path):
    a = {"w": torch.arange(6.0).reshape(2, 3), "n": torch.tensor(3)}
    b = {"n": torch.tensor(3), "w": torch.arange(6.0).reshape(2, 3).clone()}      # other order, other storage
    assert state_dict_digest(a) == state_dict_digest(b)
    torch.save({"model": a, "extra": {"note": 1}}, tmp_path / "x.pth")
    assert state_dict_digest(torch.load(tmp_path / "x.pth")["model"]) == state_dict_digest(a)
    b["w"][0, 0] = 0.5
    assert state_dict_digest(a) != state_dict_digest(b)
    assert state_dict_digest({"w": torch.zeros(2, 3)}) != state_dict_digest({"w": torch.zeros(3, 2)})


def test_release_packaging_strips_and_detects_machine_paths(tmp_path):
    """scripts/prepare_release.py: paths become file names, and its leak check sees what is left."""
    import importlib.util

    spec = importlib.util.spec_from_file_location("prepare_release", REPO / "scripts" / "prepare_release.py")
    pr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pr)
    args = {"data": "/scratch/someone/kitti/yolo/data.yaml", "project": "/home/someone/runs", "epochs": 100,
            "nested": ["/Users/someone/x.yaml", "rel/y.yaml"], "win": "C:\\Users\\someone\\w.pt"}
    assert pr.scrub_value(args) == {"data": "data.yaml", "project": "runs", "epochs": 100,
                                    "nested": ["x.yaml", "rel/y.yaml"], "win": "w.pt"}
    torch.save({"extra": pr.scrub_value(args)}, tmp_path / "clean.pth")
    torch.save({"extra": args}, tmp_path / "dirty.pth")
    assert pr.leaks(tmp_path / "clean.pth", ["someone"]) == []
    assert set(pr.leaks(tmp_path / "dirty.pth", ["someone"])) >= {"/scratch/", "/home/", "/Users/", "someone"}
