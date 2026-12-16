"""scripts/soak_report.py: the soak verdict passes a steady run and fails each kind of trouble."""

import csv
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import soak_report  # noqa: E402
from soak import FIELDS  # noqa: E402


def write_run(tmp_path, hours=3, rss_per_hour=5.0, p99_late=12.0, done=True, resets=None, live_late=20):
    path = tmp_path / "soak.csv"
    minutes = int(hours * 60)
    with path.open("w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(FIELDS)
        for m in range(1, minutes + 1):
            late = m > minutes - 60
            w.writerow([m, 60.0 * m, 1 + m // 7, 600, 8.0, 9.5, p99_late if late else 12.0, 20.0,
                        2000 + rss_per_hour * m / 60.0, 300.0, 512.0, live_late if late else 20, 25, 40 * m, m // 7])
    path.with_suffix(".json").write_text(json.dumps({"hours": hours, "rate": 10.0, "gpu": "test"}))
    path.with_suffix(".done").unlink(missing_ok=True)
    if done:
        drives = 1 + minutes // 7
        path.with_suffix(".done").write_text(json.dumps({"drives_played": drives, "minutes": minutes,
                                                         "resets": drives - 1 if resets is None else resets}))
    return path


def test_a_steady_run_passes(tmp_path):
    v = soak_report.verdict(soak_report.load(write_run(tmp_path)))
    assert v["pass"], v["checks"]
    assert set(v["checks"]) == {"finished", "latency steady", "memory", "state bounded", "restarts"}


def test_each_kind_of_trouble_fails_its_check(tmp_path):
    def failed(**kw):
        v = soak_report.verdict(soak_report.load(write_run(tmp_path, **kw)))
        return {k for k, c in v["checks"].items() if not c["pass"]}

    assert failed(rss_per_hour=80.0) == {"memory"}
    assert failed(p99_late=14.0) == {"latency steady"}                 # +17%
    assert failed(live_late=40) == {"state bounded"}
    assert failed(resets=3) == {"restarts"}
    assert failed(done=False) >= {"finished", "restarts"}


def test_the_report_prints_a_table(tmp_path, capsys):
    soak_report.main([str(write_run(tmp_path)), "--json", str(tmp_path / "v.json")])
    out = capsys.readouterr().out
    assert "| memory | pass |" in out and "verdict: PASS" in out
    assert json.loads((tmp_path / "v.json").read_text())["pass"] is True


def test_a_short_run_still_gets_a_report(tmp_path):
    v = soak_report.verdict(soak_report.load(write_run(tmp_path, hours=0.1)))
    assert set(v["checks"]) == {"finished", "latency steady", "memory", "state bounded", "restarts"}
