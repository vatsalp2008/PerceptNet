#!/usr/bin/env python
"""Record the 3D viewer (``site/viewer/``) frame by frame into a video, with headless Chrome.

    make site-serve &                     # the site at http://127.0.0.1:8765
    python scripts/capture_viewer.py --params "mode=chase&clean=1" --frames 0 376 \\
        --size 1440 810 --out outputs/videos/viewer_chase.mp4

Chrome runs headless with a software GL (SwiftShader), so no GPU or display is needed. The
script talks to it over the DevTools protocol with a minimal WebSocket client (standard library
only). For each frame it calls the viewer's ``window.__pn`` hooks (``setFrame``, then
``settle`` once the frame is rendered), takes a screenshot, and ffmpeg encodes the PNGs.
``--js`` runs extra code before each frame, with ``i`` (the drive's frame) and ``k`` (the
step, 0 to n-1) defined, e.g. to move the camera along a path in map mode. ``--steps N`` spreads
N video frames evenly over the drive frames, for a camera move slower than the drive.

``--timeline`` records a composition instead (``site/explainer/``): every 1/fps seconds it calls
``window.__ex.setTime(t)``, which resolves once that moment is drawn.
"""

from __future__ import annotations

import argparse
import base64
import itertools
import json
import os
import shutil
import socket
import struct
import subprocess
import tempfile
import time
import urllib.request
from pathlib import Path

CHROME = os.environ.get("CHROME", "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome")


class DevTools:
    """A DevTools-protocol session over a WebSocket (RFC 6455, client side, text frames)."""

    def __init__(self, ws_url: str, timeout: float = 120.0):
        rest = ws_url.split("://", 1)[1]
        hostport, path = rest.split("/", 1)
        host, port = hostport.split(":")
        self.sock = socket.create_connection((host, int(port)), timeout=timeout)
        key = base64.b64encode(os.urandom(16)).decode()
        self.sock.sendall((f"GET /{path} HTTP/1.1\r\nHost: {hostport}\r\nUpgrade: websocket\r\n"
                           f"Connection: Upgrade\r\nSec-WebSocket-Key: {key}\r\nSec-WebSocket-Version: 13\r\n\r\n").encode())
        head = b""
        while b"\r\n\r\n" not in head:
            head += self.sock.recv(1)
        if b" 101 " not in head.split(b"\r\n", 1)[0]:
            raise ConnectionError(head.decode(errors="replace"))
        self.ids = itertools.count(1)

    def _recv_exact(self, n: int) -> bytes:
        buf = b""
        while len(buf) < n:
            chunk = self.sock.recv(n - len(buf))
            if not chunk:
                raise ConnectionError("DevTools connection closed")
            buf += chunk
        return buf

    def _send(self, text: str) -> None:
        data = text.encode()
        mask = os.urandom(4)
        n = len(data)
        head = bytes([0x81]) + (bytes([0x80 | n]) if n < 126 else
                                bytes([0x80 | 126]) + struct.pack(">H", n) if n < 65536 else
                                bytes([0x80 | 127]) + struct.pack(">Q", n))
        self.sock.sendall(head + mask + bytes(b ^ mask[i % 4] for i, b in enumerate(data)))

    def _recv(self) -> str:
        parts = []
        while True:
            b0, b1 = self._recv_exact(2)
            n = b1 & 0x7F
            if n == 126:
                n = struct.unpack(">H", self._recv_exact(2))[0]
            elif n == 127:
                n = struct.unpack(">Q", self._recv_exact(8))[0]
            payload = self._recv_exact(n)
            opcode = b0 & 0x0F
            if opcode == 0x9:                                  # ping: answer, keep reading
                continue
            parts.append(payload)
            if b0 & 0x80:
                return b"".join(parts).decode()

    def call(self, method: str, **params):
        mid = next(self.ids)
        self._send(json.dumps({"id": mid, "method": method, "params": params}))
        while True:
            msg = json.loads(self._recv())
            if msg.get("id") == mid:
                if "error" in msg:
                    raise RuntimeError(f"{method}: {msg['error']}")
                return msg.get("result", {})

    def evaluate(self, expression: str, await_promise: bool = True):
        r = self.call("Runtime.evaluate", expression=expression, awaitPromise=await_promise, returnByValue=True)
        if "exceptionDetails" in r:
            raise RuntimeError(f"{expression[:80]}: {r['exceptionDetails'].get('exception', {}).get('description')}")
        return r.get("result", {}).get("value")


def start_chrome(width: int, height: int, port: int, profile: str) -> subprocess.Popen:
    args = [CHROME, "--headless=new", f"--remote-debugging-port={port}", f"--user-data-dir={profile}",
            "--use-angle=swiftshader", "--enable-unsafe-swiftshader", f"--window-size={width},{height}",
            "--hide-scrollbars", "--mute-audio", "--no-first-run", "--no-default-browser-check", "about:blank"]
    proc = subprocess.Popen(args, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    for _ in range(100):
        try:
            urllib.request.urlopen(f"http://127.0.0.1:{port}/json/version", timeout=1)
            return proc
        except OSError:
            time.sleep(0.2)
    proc.kill()
    raise RuntimeError("Chrome did not start")


def encode(frames_dir: Path, out: Path, fps: float, crf: int = 20) -> None:
    out.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-framerate", str(fps), "-i", str(frames_dir / "%06d.png"),
                    "-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", str(crf),
                    "-movflags", "+faststart", str(out)], check=True)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--base", default="http://127.0.0.1:8765/viewer/")
    p.add_argument("--params", default="mode=chase&clean=1", help="the viewer's URL parameters")
    p.add_argument("--frames", type=int, nargs=2, default=[0, 0], metavar=("FIRST", "COUNT"),
                   help="drive frames to record (COUNT 0: to the end)")
    p.add_argument("--step", type=int, default=1, help="drive frames per video frame")
    p.add_argument("--hold", type=int, default=0, help="record the first frame this many extra times")
    p.add_argument("--js", default="", help="code run before each frame (i: drive frame, k: step)")
    p.add_argument("--steps", type=int, default=0, help="video frames spread over the drive frames (0: one each)")
    p.add_argument("--timeline", action="store_true", help="record a composition through window.__ex.setTime")
    p.add_argument("--range", type=float, nargs=2, default=None, metavar=("START", "END"),
                   help="with --timeline: only these seconds (frames keep their numbers, to patch a recording)")
    p.add_argument("--no-video", action="store_true", help="keep the PNGs (--frames-dir) and skip the MP4")
    p.add_argument("--size", type=int, nargs=2, default=[1440, 810], metavar=("W", "H"))
    p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--frames-dir", default=None, help="keep the PNGs here (default: a temp dir)")
    p.add_argument("--out", default=None, help="MP4 to write")
    p.add_argument("--port", type=int, default=9333)
    args = p.parse_args(argv)

    profile = tempfile.mkdtemp(prefix="pn_chrome_")
    frames_dir = Path(args.frames_dir) if args.frames_dir else Path(tempfile.mkdtemp(prefix="pn_capture_"))
    frames_dir.mkdir(parents=True, exist_ok=True)
    proc = start_chrome(*args.size, args.port, profile)
    try:
        pages = json.loads(urllib.request.urlopen(f"http://127.0.0.1:{args.port}/json/list").read())
        dt = DevTools(next(t for t in pages if t["type"] == "page")["webSocketDebuggerUrl"])
        dt.call("Emulation.setDeviceMetricsOverride", width=args.size[0], height=args.size[1], deviceScaleFactor=1,
                mobile=False)
        sep = "&" if "?" in args.base else "?"
        dt.call("Page.navigate", url=f"{args.base}{sep}autoplay=0&{args.params}")
        hook = "__ex" if args.timeline else "__pn"
        for _ in range(600):                                   # the page and its first data
            if dt.evaluate(f"!!(window.{hook} && window.{hook}.ready)", await_promise=False):
                break
            time.sleep(0.25)
        else:
            raise RuntimeError(f"the page did not load (no window.{hook}.ready)")
        dt.evaluate(f"window.{hook}.ready")                    # every chunk / the sequence index
        t0 = time.perf_counter()
        if args.timeline:
            n = int(round(dt.evaluate("window.__ex.duration", await_promise=False) * args.fps))
            ks = range(n) if not args.range else range(int(args.range[0] * args.fps), min(n, int(args.range[1] * args.fps)))
            n = len(ks)
            for k in ks:
                dt.evaluate(f"window.__ex.setTime({k / args.fps:.6f})")
                shot = dt.call("Page.captureScreenshot", format="png")
                (frames_dir / f"{k:06d}.png").write_bytes(base64.b64decode(shot["data"]))
        else:
            total = dt.evaluate("window.__pn.frames()", await_promise=False)
            first, count = args.frames
            drive = list(range(first, total if not count else min(total, first + count), args.step))
            if args.steps:
                drive = [drive[round(k * (len(drive) - 1) / max(args.steps - 1, 1))] for k in range(args.steps)]
            drive = [drive[0]] * args.hold + drive
            n = len(drive)
            for k, i in enumerate(drive):
                js = f"const i = {i}, k = {k}; {args.js}" if args.js else ""
                dt.evaluate(f"(async () => {{ window.__pn.setFrame({i}); {js}; return await window.__pn.settle(); }})()")
                shot = dt.call("Page.captureScreenshot", format="png")
                (frames_dir / f"{k:06d}.png").write_bytes(base64.b64decode(shot["data"]))
        print(f"captured {n} frames in {time.perf_counter() - t0:.0f} s to {frames_dir}")
    finally:
        proc.terminate()
        proc.wait(timeout=10)
        shutil.rmtree(profile, ignore_errors=True)
    if not args.no_video:
        if not args.out:
            raise SystemExit("--out is needed unless --no-video")
        encode(frames_dir, Path(args.out), args.fps)
        print(f"wrote {args.out}")
    if not args.frames_dir:
        shutil.rmtree(frames_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
