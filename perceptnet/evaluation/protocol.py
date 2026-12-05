"""Val is reserved for final models (ADR-009): scoring it needs ``--final --reason``, and each use
leaves a record that ``scripts/registry.py`` merges into ``experiments/val_ledger.csv``.

Records are small JSON files under ``outputs/val_ledger/`` (one per use) rather than lines
appended to the repository's ledger, because evaluations run on a cluster copy of the code
whose ``outputs/`` is fetched back (``cluster/explorer/fetch.sh``), while the code copy itself
is overwritten at every sync.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Optional

from perceptnet.data.kitti_dataset import read_split

LEDGER_DIR = Path("outputs") / "val_ledger"


def short_path(value) -> Optional[str]:
    """``<run>/<file>`` of an absolute path: enough to identify a checkpoint, no user names."""
    if value is None:
        return None
    p = Path(str(value))
    return str(Path(p.parent.name) / p.name) if p.is_absolute() else str(p)


def touches_val(frame_ids: Iterable[str]) -> int:
    """How many of ``frame_ids`` belong to KITTI's val split."""
    return len(set(frame_ids) & set(read_split("val")))


def check_val_use(frame_ids, final: bool, reason: Optional[str], what: str, repo: Path,
                  record: Optional[dict] = None) -> None:
    """Exit unless a use of val frames is declared final; log the use when it is."""
    n = touches_val(frame_ids)
    if not n:
        return
    if not (final and reason):
        raise SystemExit(f"{what} would score {n} val frames. Val is reserved for each final model's one "
                         f"evaluation (ADR-009): rerun with --final --reason '<why>', or choose on --split dev.")
    from perceptnet.training import source_version

    now = datetime.now(timezone.utc)
    entry = {"utc": now.isoformat(timespec="seconds"), "what": what, "reason": reason, "val_frames": n,
             "code": source_version(repo),
             "argv": [short_path(a) if str(a).startswith("/") else a for a in sys.argv[1:]],
             **{k: short_path(v) if isinstance(v, str) and v.startswith("/") else v for k, v in (record or {}).items()}}
    out = Path(repo) / LEDGER_DIR / f"{now.strftime('%Y%m%dT%H%M%SZ')}_{what}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(entry, indent=2) + "\n")
    print(f"[val] logged in {out.relative_to(repo)}: {reason}")
