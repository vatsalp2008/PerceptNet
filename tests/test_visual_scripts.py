"""The scripts behind the visuals: what-if scans, the recorder's WebSocket framing, command lines."""

import importlib.util
import json
import socket
import struct
import threading
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parent.parent


def load_script(name):
    spec = importlib.util.spec_from_file_location(name, REPO / "scripts" / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


whatif = load_script("whatif_detections")
capture = load_script("capture_viewer")


def test_whatif_scans_are_seeded_per_frame_and_scenario():
    pts = np.random.default_rng(0).uniform(-10, 10, (10000, 4)).astype(np.float32)
    a = whatif.scenario_points(pts, "lidar_drop_90", "0015", 7)
    assert np.array_equal(a, whatif.scenario_points(pts, "lidar_drop_90", "0015", 7))
    assert not np.array_equal(a, whatif.scenario_points(pts, "lidar_drop_90", "0015", 8))
    assert 0.08 < len(a) / len(pts) < 0.12
    assert 0.45 < len(whatif.scenario_points(pts, "lidar_drop_50", "0015", 7)) / len(pts) < 0.55
    assert len(whatif.scenario_points(pts, "lidar_off", "0015", 7)) == 0
    assert whatif.scenario_points(pts, "camera_off", "0015", 7) is pts
    assert whatif.scenario_points(pts, "full", "0015", 7) is pts


def ws_server(replies):
    """A one-shot WebSocket server: answers the handshake, then each client text frame with the
    next reply (unmasked, as a server sends). Returns its URL and the frames it received."""
    srv = socket.socket()
    srv.bind(("127.0.0.1", 0))
    srv.listen(1)
    got = []

    def run():
        conn, _ = srv.accept()
        buf = b""
        while b"\r\n\r\n" not in buf:
            buf += conn.recv(1024)
        conn.sendall(b"HTTP/1.1 101 Switching Protocols\r\nUpgrade: websocket\r\nConnection: Upgrade\r\n\r\n")
        for reply in replies:
            b0, b1 = conn.recv(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", conn.recv(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", conn.recv(8))[0]
            mask = conn.recv(4)
            data = b""
            while len(data) < n:
                data += conn.recv(n - len(data))
            got.append(json.loads(bytes(c ^ mask[i % 4] for i, c in enumerate(data))))
            payload = json.dumps(reply(got[-1])).encode()
            head = bytes([0x81]) + (bytes([len(payload)]) if len(payload) < 126 else
                                    bytes([126]) + struct.pack(">H", len(payload)) if len(payload) < 65536 else
                                    bytes([127]) + struct.pack(">Q", len(payload)))
            conn.sendall(head + payload)
        conn.close()

    threading.Thread(target=run, daemon=True).start()
    return f"ws://127.0.0.1:{srv.getsockname()[1]}/devtools/page/x", got


def test_devtools_client_frames_requests_and_reads_large_replies():
    big = "x" * 70000                                          # a 64-bit length frame, like a screenshot
    url, got = ws_server([lambda m: {"id": m["id"], "result": {"result": {"value": 42}}},
                          lambda m: {"id": m["id"], "result": {"data": big}}])
    dt = capture.DevTools(url, timeout=10)
    assert dt.evaluate("6 * 7") == 42
    assert dt.call("Page.captureScreenshot", format="png")["data"] == big
    assert got[0]["method"] == "Runtime.evaluate" and got[1]["params"] == {"format": "png"}


@pytest.mark.parametrize("name", ["capture_viewer", "explain_frame", "whatif_detections", "export_web_scene",
                                  "speed_check", "published_mota", "soak", "soak_report",
                                  "cache_detections_2d"])
def test_command_lines_parse(name, capsys):
    mod = load_script(name)
    with pytest.raises(SystemExit) as e:
        mod.main(["--help"])
    assert e.value.code == 0
    assert "usage" in capsys.readouterr().out
