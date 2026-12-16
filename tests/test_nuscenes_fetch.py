"""cluster/explorer/nuscenes_fetch.sh: downloads and unpacks, skips what is done, stops on a refused
link, discards a damaged archive, and never writes a link (its access token) anywhere."""

from __future__ import annotations

import functools
import http.server
import os
import shutil
import socketserver
import subprocess
import sys
import tarfile
import threading
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parent.parent / "cluster" / "explorer" / "nuscenes_fetch.sh"
TOKEN = "X-Amz-Signature=sekrit0123456789abcdef"

pytestmark = pytest.mark.skipif(
    not sys.platform.startswith("linux") or shutil.which("flock") is None or shutil.which("curl") is None,
    reason="needs Linux (GNU coreutils, flock) and curl, as on the cluster's transfer node")


class _Quiet(http.server.SimpleHTTPRequestHandler):
    def log_message(self, *args):        # the request line holds the token: keep it out of test logs
        pass


@pytest.fixture
def server(tmp_path):
    root = tmp_path / "srv"
    root.mkdir()
    meta = tmp_path / "payload" / "v1.0-trainval"
    meta.mkdir(parents=True)
    (meta / "sample.json").write_text("[]\n")
    with tarfile.open(root / "v1.0-trainval_meta.tgz", "w:gz") as t:
        t.add(meta, arcname="v1.0-trainval")
    (root / "v1.0-trainval01_blobs.tgz").write_bytes(b"not a gzip archive")
    httpd = socketserver.TCPServer(("127.0.0.1", 0), functools.partial(_Quiet, directory=str(root)))
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def _run(tmp_path, links, mode=0o600):
    f = tmp_path / "links"
    f.write_text("# comment\n\n" + "\n".join(links) + "\n")
    f.chmod(mode)
    env = {**os.environ, "LINKS": str(f), "DEST": str(tmp_path / "dest"), "NEED_GB": "0", "ATTEMPTS": "2"}
    r = subprocess.run(["bash", str(SCRIPT)], env=env, capture_output=True, text=True, timeout=120)
    log = tmp_path / "dest" / "fetch.log"
    written = r.stdout + r.stderr + (log.read_text() if log.exists() else "")
    assert TOKEN not in written and "127.0.0.1" not in written
    return r, written


def test_unpacks_then_skips(tmp_path, server):
    links = [f"{server}/v1.0-trainval_meta.tgz?{TOKEN}"]
    r, out = _run(tmp_path, links)
    assert r.returncode == 0, out
    dest = tmp_path / "dest"
    assert (dest / "v1.0-trainval" / "sample.json").exists()
    assert (dest / "archives" / "v1.0-trainval_meta.tgz.done").exists()
    assert not (dest / "archives" / "v1.0-trainval_meta.tgz").exists()     # removed once unpacked
    r, out = _run(tmp_path, links)
    assert r.returncode == 0 and "v1.0-trainval_meta.tgz: already unpacked" in out


def test_refused_link_and_damaged_archive(tmp_path, server):
    r, out = _run(tmp_path, [f"{server}/v1.0-trainval02_blobs.tgz?{TOKEN}",       # 404
                             f"{server}/v1.0-trainval01_blobs.tgz?{TOKEN}"])      # not a gzip
    assert r.returncode == 1
    assert "v1.0-trainval02_blobs.tgz: download failed (curl exit 22" in out
    assert "v1.0-trainval02_blobs.tgz: downloading, attempt 2" not in out         # refused: no retry
    assert "v1.0-trainval01_blobs.tgz: unpacking failed" in out
    archives = tmp_path / "dest" / "archives"
    assert not any(archives.glob("v1.0-trainval01_blobs.tgz*"))                  # downloaded again next time
    assert "2 archive(s) failed" in out


def test_refuses_a_readable_links_file(tmp_path, server):
    r, out = _run(tmp_path, [f"{server}/v1.0-trainval_meta.tgz?{TOKEN}"], mode=0o644)
    assert r.returncode == 1 and "chmod 600" in out


def test_rejects_a_link_that_is_not_an_archive(tmp_path, server):
    r, out = _run(tmp_path, [f"{server}/download.html?{TOKEN}"])
    assert r.returncode == 1 and "v1.0-*.tgz" in out
