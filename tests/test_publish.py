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


def hit(tid, label, score, hits):
    return SimpleNamespace(id=tid, label=label, score=score, hits=hits)


def test_hysteresis_starts_at_on_and_stops_below_off():
    pub = TrackPublisher({0: {"start": 0.5, "keep": 0.3}})
    assert [t.id for t in pub([track(1, 0, 0.6)])] == [1]                         # mean 0.6 >= start
    assert [t.id for t in pub([track(1, 0, 0.2)])] == [1]                         # 0.4: below start, above keep
    assert [t.id for t in pub([track(1, 0, 0.0)])] == []                          # 0.267 < keep: stops
    assert [t.id for t in pub([track(1, 0, 0.9)])] == []                          # 0.425: needs start again
    assert [t.id for t in pub([track(1, 0, 0.9), track(2, 0, 0.45)])] == [1]      # 0.52 >= start; 2 never reached start


def test_minimum_hits_before_a_track_is_published():
    pub = TrackPublisher({0: {"start": 0.5, "min_hits": 2}})
    assert [t.id for t in pub([hit(1, 0, 0.9, 1)])] == []
    assert [t.id for t in pub([hit(1, 0, 0.9, 1)])] == []                         # coasting: still one hit
    assert [t.id for t in pub([hit(1, 0, 0.9, 2)])] == [1]
    assert [t.id for t in pub([hit(1, 0, 0.0, 2)])] == [1]                        # mean 0.675: stays


def test_publish_rules_from_numbers_and_mappings(tmp_path):
    from perceptnet.tracking.publish import publish_rule

    assert publish_rule(0.4) == {"start": 0.4, "keep": 0.4, "min_hits": 1}
    assert publish_rule(0.4, "latch")["keep"] == float("-inf")
    assert publish_rule({"start": 0.5, "keep": 0.2, "min_hits": 3}) == {"start": 0.5, "keep": 0.2, "min_hits": 3}
    for bad in ({"keep": 0.2}, {"start": 0.2, "keep": 0.5}, {"start": 0.5, "after": 2}, {True: 0.5}):
        with pytest.raises((KeyError, ValueError)):
            publish_rule(bad)
    cfg = tmp_path / "tracking.yaml"
    cfg.write_text("profiles:\n  tuned:\n    default: {}\n    publish: {Car: 0.4, Cyclist: {start: 0.6, keep: 0.3, min_hits: 2}}\n")
    loaded = load_publish_thresholds(cfg, "tuned", ("Car", "Pedestrian", "Cyclist"))
    assert loaded == {"Car": 0.4, "Cyclist": {"start": 0.6, "keep": 0.3, "min_hits": 2}}
    cfg.write_text("profiles:\n  tuned:\n    default: {}\n    publish: {Car: {on: 0.5, off: 0.3}}          # YAML booleans, not rule keys\n")
    with pytest.raises(KeyError):
        load_publish_thresholds(cfg, "tuned", ("Car",))


def choose_module():
    spec = importlib.util.spec_from_file_location("choose_publish_thresholds",
                                                  REPO / "scripts" / "choose_publish_thresholds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_rule_grid_leads_with_todays_rule_and_held_out_picks_on_the_others():
    mod = choose_module()
    grid = mod.rule_grid()
    plain = [r for r in grid if mod.is_plain(r)]
    assert grid[:len(plain)] == plain and len(plain) == len(mod.GRID)
    assert len({(r["start"], r["keep"], r["min_hits"]) for r in grid}) == len(grid)
    # setting 1 fits sequences 0 and 1, setting 0 sequence 2: held out, each loses where it was not fitted
    errors = [[5, 5, 1], [1, 1, 9]]
    r = mod.held_out(errors, np.array([10, 10, 10]), [0, 1])
    assert r["picks"] == [0, 0, 1] and r["mota"] == pytest.approx(1 - (5 + 5 + 9) / 30)
    assert mod.held_out(errors, np.array([10, 10, 10]), [0])["mota"] == pytest.approx(1 - 11 / 30)


def test_a_long_enough_lag_is_the_whole_track_mean():
    mod = choose_module()
    frames = [{"ids": np.array([1, 2]), "scores": np.array(s)} for s in ((0.9, 0.3), (0.1, 0.3), (0.1, 0.9))]
    live = mod.lag_masks([frames], 0.4, 0)[0]
    assert [m.tolist() for m in live] == [[True, False], [True, False], [False, True]]    # means so far
    assert [m.tolist() for m in live] == [m.tolist() for m in mod.publish_masks([frames], 0.4)[0]]
    late = mod.lag_masks([frames], 0.4, 10)[0]
    assert [m.tolist() for m in late] == [[False, True]] * 3                     # whole-track means 0.367, 0.5
    assert [m.tolist() for m in mod.lag_masks([frames], 0.4, 1)[0]] == [[True, False], [False, True], [False, True]]


def test_frames_without_the_camera_use_the_camera_off_rule():
    pub = TrackPublisher({0: 0.4, 1: 0.15}, camera_off={1: 0.5})
    frame = [track(1, 0, 0.45), track(2, 1, 0.3)]
    assert [t.id for t in pub(frame)] == [1, 2]                                   # with the camera: 0.15
    assert [t.id for t in pub(frame, camera=False)] == [1]                        # without: 0.5 (cars unchanged)
    assert [t.id for t in pub([track(1, 0, 0.45), track(2, 1, 0.3)], camera=True)] == [1, 2]


def test_camera_off_thresholds_come_from_their_own_map(tmp_path):
    cfg = tmp_path / "tracking.yaml"
    cfg.write_text("profiles:\n  tuned:\n    publish: {Car: 0.4, Pedestrian: 0.15}\n"
                   "    publish_camera_off: {Pedestrian: 0.5}\n")
    classes = ("Car", "Pedestrian", "Cyclist")
    assert load_publish_thresholds(cfg, "tuned", classes, key="publish_camera_off") == {"Pedestrian": 0.5}
    from perceptnet.ros2.pipeline import make_publisher

    pub = make_publisher(cfg, "tuned")
    assert pub.camera_off_rules[1]["start"] == 0.5 and pub.rules[1]["start"] == 0.15
