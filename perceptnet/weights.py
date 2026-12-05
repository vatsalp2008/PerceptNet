"""Released model weights (ADR-011): the manifest, SHA-256 checks, download and lookup.

Standard library only, so ``make weights`` (``scripts/download_weights.py``) runs before the
heavy dependencies are installed. ``perceptnet/weights_manifest.json`` lists every released
file: its asset name in the GitHub release, where it goes in a checkout, its size and SHA-256.
A file counts as a released one only if its SHA-256 matches; names alone are never trusted.
"""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import urllib.request
from pathlib import Path
from typing import Callable, Dict, Optional

MANIFEST = Path(__file__).with_name("weights_manifest.json")
REPO = Path(__file__).resolve().parent.parent


class WeightsError(RuntimeError):
    """A weights file is missing, is not the released one, or failed to download."""


def load_manifest(path=MANIFEST) -> dict:
    return json.loads(Path(path).read_text())


def file_sha256(path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def weights(manifest: Optional[dict] = None) -> Dict[str, dict]:
    """``{name: entry}`` of the released files (pointpillars, fusion_head, camera)."""
    return (manifest or load_manifest())["weights"]


def local_path(name: str, root=REPO, manifest: Optional[dict] = None) -> Path:
    """Where the released file ``name`` goes in a checkout rooted at ``root``."""
    return Path(root) / weights(manifest)[name]["path"]


def released_path(sha256: str, root=REPO, manifest: Optional[dict] = None) -> Optional[Path]:
    """Checkout path of the released file with this SHA-256 (None if no released file has it)."""
    if manifest is None and not MANIFEST.exists():
        return None
    for entry in weights(manifest).values():
        if entry["sha256"] == sha256:
            return Path(root) / entry["path"]
    return None


def url(name: str, manifest: Optional[dict] = None) -> str:
    manifest = manifest or load_manifest()
    entry = manifest["weights"][name]
    return entry.get("url") or f"{manifest['base_url'].rstrip('/')}/{entry['file']}"


def _urlopen(address: str):
    return urllib.request.urlopen(address, timeout=60)


def fetch(name: str, root=REPO, manifest: Optional[dict] = None, force: bool = False,
          urlopen: Callable = _urlopen) -> str:
    """Make ``root/<path>`` the released file ``name``: ``"present"`` if it already is, else
    ``"downloaded"``. Downloads to a temporary file next to the target and renames it only after
    size and SHA-256 match, so an interrupted or corrupted download never leaves a bad file.
    A different file already at the target is an error unless ``force``."""
    manifest = manifest or load_manifest()
    entry = manifest["weights"][name]
    dest = Path(root) / entry["path"]
    if dest.exists():
        if file_sha256(dest) == entry["sha256"]:
            return "present"
        if not force:
            raise WeightsError(f"{dest} exists but is not the released {name} file (its SHA-256 differs); "
                               "move it away or pass --force to replace it")
    address = url(name, manifest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{dest.name}.", suffix=".part", dir=dest.parent)
    try:
        h, size = hashlib.sha256(), 0
        with os.fdopen(fd, "wb") as out, urlopen(address) as response:
            for chunk in iter(lambda: response.read(1 << 20), b""):
                out.write(chunk)
                h.update(chunk)
                size += len(chunk)
        if h.hexdigest() != entry["sha256"] or size != entry.get("size", size):
            raise WeightsError(f"{address}: got {size} bytes with SHA-256 {h.hexdigest()}, expected "
                               f"{entry.get('size', '?')} bytes with {entry['sha256']}")
        umask = os.umask(0)
        os.umask(umask)
        os.chmod(tmp, 0o666 & ~umask)                 # mkstemp makes it owner-only; use normal permissions
        os.replace(tmp, dest)
    except BaseException:
        Path(tmp).unlink(missing_ok=True)
        raise
    return "downloaded"
