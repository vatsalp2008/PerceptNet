"""scripts/speed_check.py: reference velocities from labelled positions, matching and the summary."""

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "scripts"))
import speed_check as sc  # noqa: E402


def _pose(x, yaw):
    c, s = np.cos(yaw), np.sin(yaw)
    T = np.eye(4)
    T[:3, :3] = [[c, -s, 0], [s, c, 0], [0, 0, 1]]
    T[:3, 3] = [x, 0.0, 0.0]
    return T


class _Seq:
    """A drive: the vehicle drives along world x at 10 m/s, turned by ``yaw``; car 7 drives along
    world x at 5 m/s, labelled in frames 0-9 except 4 (an occluded frame)."""

    def __init__(self, yaw=0.0, frames=10):
        self.frames = list(range(frames))
        self.poses = np.stack([_pose(1.0 * f, yaw) for f in self.frames])
        self._world = {f: np.array([20.0 + 0.5 * f, 3.0, -1.0]) for f in self.frames if f != 4}

    def gt(self, frame, classes=None):
        if frame not in self._world:
            return {"ids": np.zeros(0, int), "names": np.zeros(0, object), "boxes": np.zeros((0, 7))}
        p = (np.linalg.inv(self.poses[frame]) @ np.r_[self._world[frame], 1.0])[:3]
        return {"ids": np.array([7]), "names": np.array(["Car"], dtype=object),
                "boxes": np.array([[*p, 4.0, 1.7, 1.5, 0.0]])}


@pytest.mark.parametrize("yaw", [0.0, np.pi / 2])
def test_reference_velocity_is_the_objects_own_motion_in_the_lidar_frame(yaw):
    seq = _Seq(yaw)
    paths = sc.world_tracks(seq)
    assert set(paths) == {7} and 4 not in paths[7]
    v = sc.reference_velocity(paths[7], 5)
    assert np.allclose(v, [5.0, 0.0, 0.0])                     # over the ground, not relative to the car
    assert sc.reference_velocity(paths[7], 4) is None           # not labelled in that frame
    assert sc.reference_velocity({0: np.zeros(3), 1: np.ones(3)}, 0) is None   # fewer than three
    R = seq.poses[5][:3, :3]
    box = seq.gt(5)["boxes"][0]
    track = SimpleNamespace(label=0, box=box, velocity=(R.T @ v) / sc.FPS + [0.03, 0.0, 0.0], hits=6,
                            covariance=np.eye(6) * 0.0004)       # 0.02 m/scan = 0.2 m/s
    far = SimpleNamespace(label=0, box=box + [3.0, 0, 0, 0, 0, 0, 0], velocity=np.zeros(3), hits=6)
    ped = SimpleNamespace(label=1, box=box, velocity=np.zeros(3), hits=6)  # another class: never matched
    rows = sc.frame_pairs(seq, 5, [far, track, ped], paths, gate=2.0, half_window=3)
    assert len(rows) == 1 and rows[0]["cls"] == "Car" and rows[0]["hits"] == 6
    assert np.allclose(rows[0]["ref"], (R.T @ v)[:2])
    assert np.linalg.norm(rows[0]["trk"] - rows[0]["ref"]) == pytest.approx(0.3)
    assert np.allclose(rows[0]["cov"], np.eye(2) * 0.04)        # (m/s)^2
    assert np.allclose(rows[0]["pos_cov"], np.eye(2) * 0.0004) and np.allclose(rows[0]["pos_err"], 0.0)
    scaled = sc.frame_pairs(seq, 5, [track], paths, gate=2.0, half_window=3, cov_scale={"Car": (4.0, 0.25)})
    assert np.allclose(scaled[0]["pos_cov"], np.eye(2) * 0.0016) and np.allclose(scaled[0]["cov"], np.eye(2) * 0.01)


def test_match_pairs_nearest_within_the_gate():
    a = np.array([[0.0, 0.0], [10.0, 0.0]])
    b = np.array([[10.5, 0.0], [0.2, 0.0], [50.0, 0.0]])
    assert sorted(sc.match(a, b, gate=1.0)) == [(0, 1), (1, 0)]
    assert sc.match(a, b, gate=0.3) == [(0, 1)]
    assert sc.match(np.zeros((0, 2)), b, gate=1.0) == []


def test_summary_splits_standing_moving_and_by_detections():
    def row(cls, hits, ref, trk):
        return {"cls": cls, "hits": hits, "ref": np.array(ref, float), "trk": np.array(trk, float)}

    rows = [row("Car", 1, [0.0, 0.0], [1.0, 0.0]), row("Car", 4, [5.0, 0.0], [5.0, 0.5]),
            row("Car", 9, [5.0, 0.0], [4.0, 0.0]), row("Pedestrian", 7, [1.2, 0.0], [1.2, 0.0])]
    s = sc.summarize(rows, moving=0.5)
    assert s["Car"]["all"]["n"] == 3 and s["Car"]["all"]["median"] == pytest.approx(1.0)
    assert s["Car"]["standing"]["n"] == 1 and s["Car"]["moving"]["n"] == 2
    assert [s["Car"]["by_hits"][k]["n"] for k in ("1-2", "3-5", "6+")] == [1, 1, 1]
    assert s["Car"]["moving"]["speed_bias"] == pytest.approx((np.hypot(5, 0.5) - 5 - 1.0) / 2)
    assert s["Pedestrian"]["all"]["median"] == 0.0 and s["Cyclist"]["all"] == {"n": 0}
    assert "in_95" not in s["Car"]["all"]                       # no covariance given
    honest = [dict(r, cov=np.eye(2) * 0.25) for r in rows[:3]]  # sigma 0.5 m/s: errors 1.0, 0.5, 1.0
    assert sc.summarize(honest)["Car"]["all"]["in_95"] == pytest.approx(1.0)   # all within 2.45 sigma
    tight = [dict(r, cov=np.eye(2) * 0.01) for r in rows[:3]]   # sigma 0.1: none of them inside
    assert sc.summarize(tight)["Car"]["all"]["in_95"] == 0.0
    # the factor that puts 95% inside: the 95th percentile of d^2 = e^2 / 0.25 over 5.991
    d2 = np.array([1.0, 0.25, 1.0]) / 0.25
    assert sc.summarize(honest)["Car"]["all"]["scale_velocity"] == pytest.approx(np.percentile(d2, 95) / 5.991)
    scaled = [dict(r, cov=r["cov"] * sc.summarize(honest)["Car"]["all"]["scale_velocity"]) for r in honest]
    assert sc.summarize(scaled)["Car"]["all"]["in_95"] == pytest.approx(1.0)  # the worst pair on the edge
    assert "Car" in sc._table("published tracks", s)
