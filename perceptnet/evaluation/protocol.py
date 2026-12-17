"""Val is reserved for final models (ADR-009): scoring it needs ``--final --reason``, and each use
leaves a record that ``scripts/registry.py`` merges into ``experiments/val_ledger.csv``.

Records are small JSON files under ``outputs/val_ledger/`` (one per use) rather than lines
appended to the repository's ledger, because evaluations run on a cluster copy of the code
whose ``outputs/`` is fetched back (``cluster/explorer/fetch.sh``), while the code copy itself
is overwritten at every sync.
"""

from __future__ import annotations

import getpass
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from perceptnet.data.kitti_dataset import read_split

LEDGER_DIR = Path("outputs") / "val_ledger"


def user_names() -> set:
    """This account's user names, as the environment and the password database give them."""
    names = {os.environ.get(k) for k in ("USER", "LOGNAME", "USERNAME")}
    try:
        names.add(getpass.getuser())
    except Exception:                           # no user database entry (some containers)
        pass
    return {n for n in names if n}


def short_path(value) -> Optional[str]:
    """``<run>/<file>`` of an absolute path: enough to identify a checkpoint. The user name, which
    is often one of the two (``/scratch/<user>/kitti``), becomes ``<user>``."""
    if value is None:
        return None
    p = Path(str(value))
    if not p.is_absolute():
        return str(p)
    names = user_names()
    return str(Path(*["<user>" if part in names else part for part in (p.parent.name, p.name) if part]))


def _short_arg(arg) -> str:
    """A command-line argument for the ledger: an absolute path shortened, also after ``KEY=``."""
    a = str(arg)
    if a.startswith("/"):
        return short_path(a)
    key, sep, value = a.partition("=")
    return f"{key}={short_path(value)}" if sep and value.startswith("/") else a


def touches_val(frame_ids: Iterable[str]) -> int:
    """How many of ``frame_ids`` belong to KITTI's val split."""
    return len(set(frame_ids) & set(read_split("val")))


def check_val_use(frame_ids, final: bool, reason: Optional[str], what: str, repo: Path,
                  record: Optional[dict] = None) -> None:
    """Exit unless a use of val frames is declared final; log the use when it is."""
    n = touches_val(frame_ids)
    if n:
        _require_final(n, "val frames", "--split dev", final, reason, what, repo, {"val_frames": n, **(record or {})})


def check_val_sequences(seqs, val_seqs, final: bool, reason: Optional[str], what: str, repo: Path,
                        record: Optional[dict] = None) -> None:
    """The tracking counterpart of :func:`check_val_use`: AB3DMOT's validation sequences
    (``val_seqs``) are the tracker's val, scored once per final model; the tracker is tuned on
    the other ten (ADR-009)."""
    n = len(set(seqs) & set(val_seqs))
    if n:
        _require_final(n, "val tracking sequences", "--seqs tune", final, reason, what, repo,
                       {"val_sequences": n, **(record or {})})


def check_val_scenes(scenes, final: bool, reason: Optional[str], what: str, repo: Path,
                     record: Optional[dict] = None) -> None:
    """The nuScenes counterpart (ADR-013): the official val split's scenes are scored once per final
    model; models are chosen on ``nuscenes_dev``, held-out train scenes."""
    from perceptnet.data.nuscenes_infos import read_scene_split

    n = len(set(scenes) & set(read_scene_split("nuscenes_val")))
    if n:
        _require_final(n, "nuScenes val scenes", "--split nuscenes_dev", final, reason, what, repo,
                       {"val_scenes": n, **(record or {})})


def _require_final(n: int, unit: str, instead: str, final: bool, reason: Optional[str], what: str, repo: Path,
                   record: dict) -> None:
    if not (final and reason):
        raise SystemExit(f"{what} would score {n} {unit}. Val is reserved for each final model's one "
                         f"evaluation (ADR-009): rerun with --final --reason '<why>', or choose on {instead}.")
    from perceptnet.training import source_version

    now = datetime.now(timezone.utc)
    entry = {"utc": now.isoformat(timespec="seconds"), "what": what, "reason": reason,
             "code": source_version(repo),
             "argv": [_short_arg(a) for a in sys.argv[1:]],
             **{k: short_path(v) if isinstance(v, str) and v.startswith("/") else v for k, v in record.items()}}
    out = Path(repo) / LEDGER_DIR / f"{now.strftime('%Y%m%dT%H%M%SZ')}_{what}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"[val] logged in {out.relative_to(repo)}: {reason}")
