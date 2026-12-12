"""Track publishing for the live node: AB3DMOT's mean-score threshold, applied as tracks run."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from perceptnet.tracking.publish import TrackPublisher
from perceptnet.tracking.tracker import load_publish_thresholds

REPO = Path(__file__).resolve().parent.parent


def track(tid, label, score):
    return SimpleNamespace(id=tid, label=label, score=score)


def test_a_track_is_published_while_its_mean_score_reaches_the_threshold():
    pub = TrackPublisher({0: 0.5})
    assert [t.id for t in pub([track(1, 0, 0.9), track(2, 0, 0.3)])] == [1]
    assert [t.id for t in pub([track(1, 0, 0.2), track(2, 0, 0.7)])] == [1, 2]     # means 0.55 and 0.5 (>=)
    assert [t.id for t in pub([track(1, 0, 0.0), track(2, 0, 0.5)])] == [2]        # 0.367 and 0.5
    assert pub.mean(1) == pytest.approx(1.1 / 3)


def test_classes_without_a_threshold_are_always_published_and_old_ids_are_forgotten():
    pub = TrackPublisher({0: 0.9}, forget_after=2)
    assert [t.id for t in pub([track(5, 1, 0.01)])] == [5]                        # Pedestrian: no threshold
    pub([track(6, 0, 0.95)])
    for _ in range(3):
        pub([])
    assert pub.mean(5) is None and pub.mean(6) is None
    assert [t.id for t in pub([track(6, 0, 0.1)])] == []                          # a new start, not the old mean


def test_publish_thresholds_come_from_the_profile(tmp_path):
    cfg = tmp_path / "tracking.yaml"
    cfg.write_text("profiles:\n  spec: {default: {}}\n  tuned:\n    default: {}\n    publish: {Car: 0.4, Cyclist: 0.2}\n")
    assert load_publish_thresholds(cfg, "tuned", ("Car", "Pedestrian", "Cyclist")) == {"Car": 0.4, "Cyclist": 0.2}
    assert load_publish_thresholds(cfg, "spec", ("Car",)) == {}
    with pytest.raises(KeyError):
        load_publish_thresholds(cfg, "tuned", ("Car",))                          # Cyclist is not a class here
    real = load_publish_thresholds(REPO / "configs" / "tracking.yaml", "tuned", ("Car", "Pedestrian", "Cyclist"))
    assert set(real) <= {"Car", "Pedestrian", "Cyclist"}


def test_published_frames_and_their_mota():
    spec = importlib.util.spec_from_file_location("choose_publish_thresholds",
                                                  REPO / "scripts" / "choose_publish_thresholds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    box = np.array([[20.0, 0.0, -1.0, 4.0, 1.6, 1.5, 0.0]])
    frames = [{"ids": np.array([7]), "types": np.array(["car"], dtype=object), "boxes": box,
               "bbox": np.array([[500.0, 150.0, 560.0, 220.0]]), "scores": np.array([s])} for s in (0.9, 0.1, 0.1)]
    kept = mod.publish_frames([frames], 0.4)[0]
    assert [len(f["ids"]) for f in kept] == [1, 1, 0]                              # means 0.9, 0.5, 0.367
    everything = mod.publish_frames([frames], -np.inf)[0]
    assert all(np.array_equal(a["scores"], b["scores"]) for a, b in zip(everything, frames))


def test_the_current_score_rule_ignores_the_history():
    pub = TrackPublisher({0: 0.5}, rule="current")
    assert [t.id for t in pub([track(1, 0, 0.9)])] == [1]
    assert [t.id for t in pub([track(1, 0, 0.2)])] == []                          # mean 0.55, current 0.2
    with pytest.raises(ValueError):
        TrackPublisher({}, rule="median")


def test_a_latched_track_stays_published():
    pub = TrackPublisher({0: 0.5}, rule="latch")
    assert [t.id for t in pub([track(1, 0, 0.9)])] == [1]
    assert [t.id for t in pub([track(1, 0, 0.0)])] == [1]                         # mean 0.45: still published
    assert [t.id for t in pub([track(2, 0, 0.4)])] == []                          # never qualified
