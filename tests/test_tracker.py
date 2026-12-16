"""Unit tests for the AB3DMOT tracker: Kalman filter, association, ID lifecycle."""

import numpy as np
import pytest

from perceptnet.tracking.hungarian import associate
from perceptnet.tracking.kalman_filter_3d import KalmanFilter3D
from perceptnet.tracking.tracker import Tracker, TrackerConfig, count_id_switches


def make_box(x, y=0.0, z=0.0, dx=4.0, dy=2.0, dz=1.5, heading=0.0):
    return np.array([x, y, z, dx, dy, dz, heading], dtype=float)


# --------------------------------------------------------------------------- #
# Kalman filter
# --------------------------------------------------------------------------- #
def test_kf_recovers_constant_velocity():
    kf = KalmanFilter3D(make_box(0.0))
    vx = 0.5
    for step in range(1, 15):
        kf.predict()
        kf.update(make_box(vx * step))
    assert np.isclose(kf.velocity[0], vx, atol=0.05)
    assert abs(kf.velocity[1]) < 0.05 and abs(kf.velocity[2]) < 0.05


def test_kf_tracks_position():
    kf = KalmanFilter3D(make_box(0.0))
    for step in range(1, 8):
        kf.predict()
        kf.update(make_box(step * 1.0))
    assert np.isclose(kf.box[0], 7.0, atol=0.3)


def test_kf_heading_no_180_snap():
    # Heading near +pi then a measurement near -pi (same orientation, wrapped).
    kf = KalmanFilter3D(make_box(0.0, heading=np.pi - 0.05))
    kf.predict()
    kf.update(make_box(0.0, heading=-np.pi + 0.05))
    # Should stay near pi/-pi (same physical heading), not jump to ~0.
    assert min(abs(kf.box[6] - np.pi), abs(kf.box[6] + np.pi)) < 0.2


# --------------------------------------------------------------------------- #
# Hungarian association
# --------------------------------------------------------------------------- #
def test_associate_basic_match():
    iou = np.array([[0.9, 0.0], [0.0, 0.8]])
    matches, ud, ut = associate(iou, iou_threshold=0.1)
    assert sorted(matches) == [(0, 0), (1, 1)]
    assert ud == [] and ut == []


def test_associate_threshold_rejects_low_iou():
    iou = np.array([[0.05]])
    matches, ud, ut = associate(iou, iou_threshold=0.1)
    assert matches == [] and ud == [0] and ut == [0]


def test_associate_empty():
    matches, ud, ut = associate(np.zeros((0, 3)), 0.1)
    assert matches == [] and ud == [] and ut == [0, 1, 2]


# --------------------------------------------------------------------------- #
# Tracker lifecycle
# --------------------------------------------------------------------------- #
def test_single_object_keeps_stable_id():
    tracker = Tracker(iou_threshold=0.1, max_age=3, min_hits=1)
    ids = []
    for step in range(6):
        out = tracker.update(make_box(step * 0.5)[None, :])
        assert len(out) == 1
        ids.append(out[0].id)
    assert len(set(ids)) == 1            # never switched


def test_two_objects_distinct_ids():
    tracker = Tracker(iou_threshold=0.1, max_age=3, min_hits=1)
    seen = set()
    for step in range(5):
        boxes = np.stack([make_box(step * 0.5), make_box(step * 0.5 + 30.0)])
        out = tracker.update(boxes)
        assert len(out) == 2
        seen.update(o.id for o in out)
    assert len(seen) == 2                 # exactly two identities total


def test_new_object_gets_new_id():
    tracker = Tracker(iou_threshold=0.1, max_age=3, min_hits=1)
    out1 = tracker.update(make_box(0.0)[None, :])
    # Add a second, well-separated object on frame 2.
    out2 = tracker.update(np.stack([make_box(0.5), make_box(40.0)]))
    ids2 = {o.id for o in out2}
    assert out1[0].id in ids2 and len(ids2) == 2


def test_disappeared_track_is_culled():
    tracker = Tracker(iou_threshold=0.1, max_age=3, min_hits=1)
    for step in range(4):
        tracker.update(make_box(step * 0.5)[None, :])
    assert len(tracker.active_ids) == 1
    # Stop detecting; after max_age missed frames the track is removed.
    for _ in range(5):
        tracker.update(np.zeros((0, 7)))
    assert tracker.active_ids == []


def test_velocity_sign_is_correct():
    tracker = Tracker(min_hits=1)
    out = None
    for step in range(10):
        out = tracker.update(make_box(step * 1.0)[None, :])
    assert out[0].velocity[0] > 0.5      # moving in +x


def test_count_id_switches():
    # gt object 0 assigned track 5 then 5 then 7 (one switch); object 1 stable.
    frames = [{0: 5, 1: 9}, {0: 5, 1: 9}, {0: 7, 1: 9}]
    assert count_id_switches(frames) == 1


# --------------------------------------------------------------------------- #
# TrackerConfig options (plan A4); defaults are the spec's tracker
# --------------------------------------------------------------------------- #
def test_spec_config_is_the_default_tracker():
    from perceptnet.tracking.tracker import TrackerConfig

    rng = np.random.default_rng(0)
    plain, configured = Tracker(), Tracker(config=TrackerConfig())
    for step in range(12):
        boxes = np.stack([make_box(step * 0.5 + rng.normal(0, 0.05)), make_box(30 + step * 0.3)])
        keep = rng.random(2) > 0.3                                       # objects missed at random
        a = plain.update(boxes[keep], scores=rng.random(keep.sum()))
        b = configured.update(boxes[keep], scores=rng.random(keep.sum()))
        assert [(t.id, t.time_since_update) for t in a] == [(t.id, t.time_since_update) for t in b]
        assert all(np.allclose(x.box, y.box) for x, y in zip(a, b))


def test_coasting_reports_missed_tracks_with_decayed_scores():
    from perceptnet.tracking.tracker import TrackerConfig

    tracker = Tracker(config=TrackerConfig(coast_frames=2, coast_decay=0.5))
    for step in range(3):
        tracker.update(make_box(step * 0.5)[None, :], scores=np.array([0.8]))
    out = [tracker.update(np.zeros((0, 7))) for _ in range(3)]
    assert [len(o) for o in out] == [1, 1, 0]                            # coasts two frames, then hides
    assert out[0][0].score == pytest.approx(0.4) and out[1][0].score == pytest.approx(0.2)
    assert out[0][0].box[0] > 1.0                                        # at its predicted position
    assert len(Tracker().update(np.zeros((0, 7)))) == 0


def test_two_stage_association_lets_weak_detections_extend_but_not_start_tracks():
    from perceptnet.tracking.tracker import TrackerConfig

    tracker = Tracker(config=TrackerConfig(score_high=0.5))
    first = tracker.update(make_box(0.0)[None, :], scores=np.array([0.9]))
    # a weak detection of the same object extends its track; a weak one elsewhere starts none
    out = tracker.update(np.stack([make_box(0.4), make_box(40.0)]), scores=np.array([0.2, 0.2]))
    assert [t.id for t in out] == [first[0].id]
    assert len(tracker.tracks) == 1


def test_profiles_load_with_per_class_overrides(tmp_path):
    from perceptnet.tracking.tracker import TrackerConfig, load_tracking_profile

    (tmp_path / "t.yaml").write_text(
        "profiles:\n  a:\n    default: {max_age: 2}\n    classes: {Pedestrian: {coast_frames: 1}}\n")
    cfg = load_tracking_profile(tmp_path / "t.yaml", "a", ("Car", "Pedestrian"))
    assert cfg["Car"] == TrackerConfig(max_age=2) and cfg["Pedestrian"].coast_frames == 1
    with pytest.raises(KeyError):
        load_tracking_profile(tmp_path / "t.yaml", "b", ("Car",))
    with pytest.raises(KeyError):
        TrackerConfig.from_dict({"gate": 0.2})
    spec = load_tracking_profile("configs/tracking.yaml", "spec", ("Car",))["Car"]
    assert spec == TrackerConfig()                                        # the committed spec profile


# --------------------------------------------------------------------------- #
# The batched backend (plan P5) reports the reference's tracks
# --------------------------------------------------------------------------- #
def _sequence(seed=0, frames=60, objects=12):
    """Moving boxes with misses, births and deaths, heading flips by pi, mixed scores and labels."""
    rng = np.random.default_rng(seed)
    pos = np.c_[rng.uniform(5, 40, objects), rng.uniform(-15, 15, objects), rng.uniform(-1.5, -0.5, objects)]
    vel = np.c_[rng.normal(0, 0.4, objects), rng.normal(0, 0.2, objects), np.zeros(objects)]
    size = np.c_[rng.uniform(0.6, 4.5, objects), rng.uniform(0.6, 1.9, objects), rng.uniform(1.4, 1.8, objects)]
    yaw = rng.uniform(-np.pi, np.pi, objects)
    alive = (rng.integers(0, frames // 2, objects), rng.integers(frames // 2, frames, objects))
    out = []
    for f in range(frames):
        pos = pos + vel
        seen = (alive[0] <= f) & (f < alive[1]) & (rng.random(objects) > 0.15)
        heading = yaw + rng.normal(0, 0.05, objects) + np.where(rng.random(objects) < 0.1, np.pi, 0.0)
        boxes = np.c_[pos + rng.normal(0, 0.08, (objects, 3)), size, heading][seen]
        out.append((boxes, rng.uniform(0.2, 0.99, len(boxes)), rng.integers(0, 3, len(boxes))))
    return out


def _ego(f):
    a = 0.01 * np.sin(f / 5.0)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1]]
    T[:3, 3] = [-0.8, 0.05 * np.cos(f / 7.0), 0.0]
    return T


@pytest.mark.parametrize("ego", [False, True])
@pytest.mark.parametrize("config", [
    TrackerConfig(),
    TrackerConfig(min_hits=2, coast_frames=2, coast_decay=0.6, score_high=0.5, max_age=4,
                  p0=[5.0] * 7 + [500.0] * 3, q=[0.5] * 7 + [0.02] * 3, r=[0.4] * 7),
])
def test_batched_tracker_reports_the_reference_tracks(config, ego):
    ref = Tracker(config=config, backend="reference")
    fast = Tracker(config=config, backend="batched")
    assert type(fast).__name__ == "BatchedTracker" and type(ref) is Tracker
    for f, (boxes, scores, labels) in enumerate(_sequence(seed=int(ego))):
        T = _ego(f) if ego and f else None
        a = ref.update(boxes, scores, labels, ego_transform=T)
        b = fast.update(boxes, scores, labels, ego_transform=T)
        assert [(s.id, s.label, s.score, s.age, s.hits, s.time_since_update) for s in a] == \
               [(s.id, s.label, s.score, s.age, s.hits, s.time_since_update) for s in b], f"frame {f}"
        for sa, sb in zip(a, b):
            assert np.array_equal(sa.box, sb.box) and np.array_equal(sa.velocity, sb.velocity), f"frame {f}"
            assert sa.covariance.shape == (6, 6) and np.allclose(sa.covariance, sb.covariance), f"frame {f}"
        assert ref.active_ids == fast.active_ids
    assert len(fast.tracks) == len(ref.tracks)


def test_batched_iou_matches_the_reference():
    from perceptnet.geometry.iou import iou_3d
    from perceptnet.tracking.batched import iou_3d_batched

    rng = np.random.default_rng(3)
    a = np.c_[rng.uniform(0, 8, (60, 3)), rng.uniform(0.5, 4, (60, 3)), rng.uniform(-np.pi, np.pi, 60)]
    b = np.r_[a[:20] + rng.normal(0, 0.3, (20, 7)), a[20:25],                     # near, and identical
              np.c_[rng.uniform(0, 8, (25, 3)), rng.uniform(0.5, 4, (25, 3)), rng.uniform(-np.pi, np.pi, 25)]]
    want, got = iou_3d(a, b), iou_3d_batched(a, b)
    assert np.allclose(got, want, rtol=0, atol=1e-12) and np.array_equal(got > 0, want > 0)
    assert (want > 0).sum() > 50 and np.allclose(np.diag(got[20:25, 20:25]), 1.0)
    assert iou_3d_batched(np.zeros((0, 7)), b).shape == (0, len(b))


def test_covariance_scale_loads_per_class_with_defaults(tmp_path):
    from perceptnet.tracking.tracker import load_covariance_scale

    f = tmp_path / "t.yaml"
    f.write_text("profiles:\n  a:\n    covariance_scale: {Car: {position: 0.1, velocity: 0.02}}\n  b: {}\n"
                 "  c:\n    covariance_scale: {Truck: {position: 1}}\n")
    assert load_covariance_scale(f, "a", ("Car", "Pedestrian")) == {"Car": (0.1, 0.02), "Pedestrian": (1.0, 1.0)}
    assert load_covariance_scale(f, "b", ("Car",)) == {"Car": (1.0, 1.0)}
    with pytest.raises(ValueError):
        load_covariance_scale(f, "c", ("Car",))
