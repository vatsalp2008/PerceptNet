"""Where a frame's time goes: stage clocks that cost nothing when off.

    PERCEPTNET_PROFILE=1 python scripts/benchmark.py --node ...     # or profiling.enable()

:func:`stage` marks a pipeline stage (``pillarize``, ``pfn``, ``scatter``, ``dense``,
``decode``, ``nms``, ``gather``, ``camera``, ``roi``, ``head``, ...). Outside an open
:func:`frame` it returns a shared no-op object, so with profiling off the hooks in the
model cost one thread-local lookup per stage. Inside a frame each stage records:

* **host time**: ``perf_counter`` at entry and exit. That is how long the Python thread
  spent issuing the stage's work, plus any wait where an operation synchronizes.
* **GPU time**: two CUDA events on the current stream. They are read only after the frame
  ends, once the caller has synchronized, so measuring adds no synchronization.
* **an NVTX range** of the same name, for Nsight Systems.

Stages nest. A stage opened inside another is recorded as ``outer/inner`` (for example
``propose/pillarize``), so the sums can be checked against the enclosing stage.
:func:`count_syncs` counts the host-device synchronizations a block makes
(``torch.cuda.set_sync_debug_mode``), and :func:`environment` records what a
measurement ran on.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import platform
import subprocess
import threading
import time
import warnings
from collections import Counter, defaultdict
from pathlib import Path
from typing import Dict, Iterable, List, Optional

import numpy as np
import torch

_enabled = os.environ.get("PERCEPTNET_PROFILE", "") == "1"
_local = threading.local()                  # the open frame, per thread (the ROS node has workers)


def enabled() -> bool:
    return _enabled


def enable(on: bool = True) -> None:
    global _enabled
    _enabled = bool(on)


class _NullStage:
    __slots__ = ()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


_NULL = _NullStage()


class FrameRecord:
    """The stages of one frame, in the order they finished."""

    def __init__(self, cuda: bool):
        self.cuda = cuda
        self.stack: List[str] = []
        self.entries: list = []                 # (name, host seconds, start event, end event)

    def host_ms(self) -> Dict[str, float]:
        out = defaultdict(float)
        for name, host_s, _, _ in self.entries:
            out[name] += 1000.0 * host_s
        return dict(out)

    def gpu_ms(self) -> Dict[str, float]:
        """GPU time per stage. Call after the frame's work has finished (e.g. after a sync)."""
        out = defaultdict(float)
        for name, _, e0, e1 in self.entries:
            if e0 is not None:
                out[name] += e0.elapsed_time(e1)
        return dict(out)


class _Stage:
    __slots__ = ("rec", "name", "t0", "e0")

    def __init__(self, rec: FrameRecord, name: str):
        self.rec, self.name, self.e0 = rec, name, None

    def __enter__(self):
        rec = self.rec
        rec.stack.append(self.name)
        self.name = "/".join(rec.stack)
        if rec.cuda:
            torch.cuda.nvtx.range_push(self.name)
            self.e0 = torch.cuda.Event(enable_timing=True)
            self.e0.record()
        self.t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        host = time.perf_counter() - self.t0
        rec, e1 = self.rec, None
        if rec.cuda:
            e1 = torch.cuda.Event(enable_timing=True)
            e1.record()
            torch.cuda.nvtx.range_pop()
        rec.stack.pop()
        rec.entries.append((self.name, host, self.e0, e1))
        return False


def stage(name: str):
    """Time ``name`` within the current thread's open frame (a no-op otherwise)."""
    rec = getattr(_local, "frame", None)
    return _NULL if rec is None else _Stage(rec, name)


@contextlib.contextmanager
def frame(cuda: Optional[bool] = None):
    """Record the stages run inside the block; yields the :class:`FrameRecord`, or None when
    profiling is off. ``cuda`` defaults to whether a GPU is available."""
    if not _enabled:
        yield None
        return
    rec = FrameRecord(torch.cuda.is_available() if cuda is None else cuda)
    prev = getattr(_local, "frame", None)
    _local.frame = rec
    try:
        yield rec
    finally:
        _local.frame = prev


def summarize(rows: Iterable[Dict[str, float]]) -> Dict[str, Dict[str, float]]:
    """``{stage: {p50, p99, mean}}`` over frames, from per-frame ``{stage: ms}`` dicts."""
    per = defaultdict(list)
    for row in rows:
        for k, v in row.items():
            per[k].append(v)
    return {k: {"p50": float(np.percentile(v, 50)), "p99": float(np.percentile(v, 99)), "mean": float(np.mean(v)),
                "frames": len(v)} for k, v in per.items()}


@contextlib.contextmanager
def count_syncs():
    """Count the synchronizing CUDA operations (``.item()``, ``.cpu()``, ``nonzero``, masked
    indexing, ...) run in the block on this thread. Yields a dict that holds, after the block,
    ``n`` and ``where`` (a Counter of ``file:line``). Empty without CUDA."""
    result = {"n": 0, "where": Counter()}
    if not torch.cuda.is_available():
        yield result
        return
    previous = torch.cuda.get_sync_debug_mode()
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        torch.cuda.set_sync_debug_mode("warn")
        try:
            yield result
        finally:
            torch.cuda.set_sync_debug_mode(previous)
    # PyTorch's own text for a synchronizing operation; enabling the mode also warns, once per
    # process, that it is "a prototype feature [...] synchronizing operations", which is no sync
    syncs = [w for w in caught if "called a synchronizing CUDA operation" in str(w.message)]
    result["n"] = len(syncs)
    result["where"] = Counter(f"{Path(w.filename).name}:{w.lineno}" for w in syncs)


def _nvidia_smi() -> dict:
    fields = "name,driver_version,clocks.sm,clocks.max.sm,clocks.mem,power.draw,temperature.gpu,pstate"
    try:
        out = subprocess.run(["nvidia-smi", f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                             capture_output=True, text=True, timeout=10, check=True).stdout.strip().splitlines()
    except (OSError, subprocess.SubprocessError):
        return {}
    index = torch.cuda.current_device() if torch.cuda.is_available() else 0
    values = [v.strip() for v in out[min(index, len(out) - 1)].split(",")] if out else []
    return dict(zip(fields.split(","), values))


def environment(engines: Iterable = ()) -> dict:
    """Software, GPU state (clocks, power, temperature) and engine fingerprints of a
    measurement. No user or host names: on a cluster the Slurm node and job are recorded."""
    env = {"python": platform.python_version(), "torch": torch.__version__, "platform": platform.platform(),
           "machine": platform.machine(), "cpu_count": os.cpu_count(), "torch_threads": torch.get_num_threads(),
           "slurm_node": os.environ.get("SLURMD_NODENAME"), "slurm_job": os.environ.get("SLURM_JOB_ID"),
           "cpu_affinity": len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else None,
           "thread_env": {k: os.environ.get(k) for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS",
                                                          "MKL_NUM_THREADS", "OMP_WAIT_POLICY")},
           "profiling": _enabled}
    try:
        from threadpoolctl import threadpool_info

        env["thread_pools"] = [{"api": p["internal_api"], "threads": p["num_threads"]} for p in threadpool_info()]
    except ImportError:
        pass
    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(torch.cuda.current_device())
        env.update({"gpu": props.name, "compute_capability": f"{props.major}.{props.minor}",
                    "cuda_runtime": torch.version.cuda, "cudnn": torch.backends.cudnn.version(),
                    "tf32_cudnn": torch.backends.cudnn.allow_tf32,
                    "tf32_override": os.environ.get("NVIDIA_TF32_OVERRIDE"), "nvidia_smi": _nvidia_smi()})
    try:
        import tensorrt

        env["tensorrt"] = tensorrt.__version__
    except ImportError:
        pass
    fingerprints = {}
    for e in engines:
        p = Path(e)
        if p.is_file():
            fingerprints[p.name] = hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    if fingerprints:
        env["engines"] = fingerprints
    return env
