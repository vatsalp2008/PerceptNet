"""Small shared utilities (device selection, seeding)."""

from __future__ import annotations


def get_device(prefer: str = "auto"):
    """Return the best available torch device.

    Preference order for ``"auto"``: CUDA > MPS (Apple) > CPU. Pass an explicit
    string (``"cpu"``, ``"cuda"``, ``"mps"``) to force one. Centralizing this avoids
    scattered ``cuda.is_available()`` checks and makes the MPS fallback explicit.
    """
    import torch

    if prefer not in ("auto",):
        return torch.device(prefer)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def apply_overrides(cfg: dict, assignments) -> dict:
    """Apply ``section.key=value`` assignments to a nested config dict, in place (``--set``).

    Values are parsed as YAML (``0.5``, ``[0.6, 0.5, 0.5]``, ``false``, ``null``). The key must
    already exist, so a typo fails instead of silently adding an unused setting; prefix it with
    ``+`` to add a new key on purpose.
    """
    import yaml

    for assignment in assignments or ():
        key, sep, raw = assignment.partition("=")
        if not sep or not key:
            raise ValueError(f"--set expects key=value, got {assignment!r}")
        new = key.startswith("+")
        parts = key.lstrip("+").split(".")
        node = cfg
        for i, part in enumerate(parts[:-1]):
            if not isinstance(node.get(part), dict):
                if not new:
                    raise KeyError(f"--set {key}: no section {'.'.join(parts[:i + 1])!r}")
                node[part] = {}
            node = node[part]
        if parts[-1] not in node and not new:
            raise KeyError(f"--set {key}: no setting {'.'.join(parts)!r} (prefix with + to add one)")
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


# Independent random streams for per-sample randomness (ADR-009). Never renumber: a stream's
# number is part of every seed derived from it.
RNG_STREAMS = {"shuffle": 0, "augment": 1, "gt_sampling": 2, "degrade": 3, "fusion": 4, "jitter": 5,
               "road_plane": 6, "beam_sim": 7, "paint_dropout": 8}


def sample_rng(seed: int, epoch: int, index: int, stream: str):
    """A NumPy generator determined only by ``(seed, epoch, index, stream)``.

    Training draws every random decision for a sample (augmentation, pasted objects, dropout)
    from such generators, so the data a run sees depends on nothing but its seed: not on the
    number of DataLoader workers, the order workers pick up samples, or how many times a job
    was stopped and resumed. Streams are independent of each other.
    """
    import numpy as np

    return np.random.default_rng(np.random.SeedSequence([int(seed), int(epoch), int(index), RNG_STREAMS[stream]]))


def seed_everything(seed: int = 0) -> None:
    """Seed Python, NumPy, and torch RNGs for reproducible runs."""
    import random

    import numpy as np

    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # pragma: no cover
        pass


def limit_cpu_threads(threads=None, blas_threads: int = 1) -> dict:
    """Size the CPU thread pools to the CPUs this process may use (plan P1).

    Two pools sized to all of the process's cores starve each other. After a NumPy matrix
    product, OpenBLAS's workers keep spinning; PyTorch's next parallel region then waits for
    workers that cannot get a core. The NumPy work per scan here is small (projecting one
    cloud), so BLAS gets ``blas_threads`` and PyTorch ``threads`` (default: every CPU in the
    process's affinity mask). Returns what was applied. Needs ``threadpoolctl`` for the BLAS
    limit; without it only PyTorch is set.
    """
    import os

    import torch

    n = threads or (len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1)
    torch.set_num_threads(max(1, int(n)))
    applied = {"torch": torch.get_num_threads()}
    try:
        from threadpoolctl import threadpool_limits

        threadpool_limits(limits=int(blas_threads), user_api="blas")
        applied["blas"] = int(blas_threads)
    except ImportError:
        pass
    return applied
