"""perceptnet.data.lidar_rings and beam simulation (plan A5)."""

import pickle
from pathlib import Path

import numpy as np
import pytest

from perceptnet.data.gt_sampling import GTSampler, add_rings_to_database, build_gt_database
from perceptnet.data.kitti_dataset import KITTIDataset
from perceptnet.data.lidar_rings import (BEAM_SIM_MODES, HDL64_ELEVATIONS_DEG, beam_sim_keep, elevation_rings,
                                         point_rings, scan_rings)

FIXTURE = Path(__file__).parent / "fixtures" / "mini_kitti"


def synthetic_scan(seed=0, drop=0.1, sky_deg=6.0):
    """A 64-laser scan stored laser by laser, each laser one azimuth turn from forward (0);
    the top laser returns nothing for its first ``sky_deg`` (sky), as in KITTI scans."""
    rng = np.random.default_rng(seed)
    pts, rings = [], []
    for ring, elev in enumerate(np.radians(HDL64_ELEVATIONS_DEG)):
        az = np.linspace(0, 2 * np.pi, 1800, endpoint=False)
        keep = rng.random(len(az)) > drop                               # missing returns
        if ring == 0:
            keep &= az > np.radians(sky_deg)
        az, r = az[keep], rng.uniform(5, 60, keep.sum())
        pts.append(np.c_[r * np.cos(az), r * np.sin(az), r * np.tan(elev), rng.random(keep.sum())])
        rings.append(np.full(keep.sum(), ring))
    return np.concatenate(pts).astype(np.float32), np.concatenate(rings)


def test_rings_follow_the_scan_order():
    pts, truth = synthetic_scan()
    assert np.array_equal(scan_rings(pts), truth)
    shuffled = np.random.default_rng(1).permutation(len(pts))
    assert scan_rings(pts[shuffled]) is None                            # no scan order left
    assert np.array_equal(point_rings(pts[shuffled]), truth[shuffled])  # elevation fallback
    assert np.array_equal(elevation_rings(pts), truth)


def test_beam_sim_modes():
    pts, rings = synthetic_scan(drop=0.0)
    rng = np.random.default_rng(0)
    half = beam_sim_keep(rings, "rings_1_of_2", rng)
    assert len(np.unique(rings[half])) == 32 and len(np.unique(rings[half] % 2)) == 1
    third = beam_sim_keep(rings, "rings_1_of_3", rng)
    assert len(np.unique(rings[third])) in (21, 22) and len(np.unique(rings[third] % 3)) == 1
    quarter = beam_sim_keep(rings, "rings_1_of_2_points_1_of_2", rng)
    assert len(np.unique(rings[quarter])) == 32 and quarter.sum() == half.sum() // 2
    m = quarter[rings == rings[quarter][0]]                             # one kept ring, in azimuth order
    assert (m[::2].all() and not m[1::2].any()) or (m[1::2].all() and not m[::2].any())   # every second point
    with pytest.raises(ValueError):
        beam_sim_keep(rings, "rings_1_of_4", rng)
    offsets = {tuple(np.unique(rings[beam_sim_keep(rings, "rings_1_of_2", np.random.default_rng(s))] % 2))
               for s in range(10)}
    assert offsets == {(0,), (1,)}                                      # both parities get drawn


def test_database_rings_built_or_added_match(tmp_path):
    full = KITTIDataset(FIXTURE, fov_only=False, load_image=False)
    build_gt_database(full, tmp_path / "with", tmp_path / "with.pkl", rings=True, log_every=0)
    build_gt_database(full, tmp_path / "later", tmp_path / "later.pkl", log_every=0)
    assert add_rings_to_database(full, tmp_path / "later.pkl", log_every=0) > 0
    db = pickle.loads((tmp_path / "later.pkl").read_bytes())
    for infos in db["infos"].values():
        for info in infos:
            ring = np.fromfile(tmp_path / "later" / info["ring_path"], dtype=np.uint8)
            assert len(ring) == info["num_points"]
            assert np.array_equal(ring, np.fromfile(tmp_path / "with" / info["ring_path"], dtype=np.uint8))
    sampler = GTSampler(tmp_path / "later.pkl", ("Car", "Pedestrian", "Cyclist"), {"Car": 3}, min_points={},
                        skip_difficulty=(), seed=0, limit_whole_scene=False, rings=True)
    pts = np.c_[np.full((10, 3), 100.0, np.float32), np.zeros((10, 2), np.float32)]   # far from any object
    out, boxes, _ = sampler(pts, np.zeros((0, 7)), np.zeros(0, dtype=np.int64))
    assert len(boxes) > 0 and out.shape[1] == 5 and len(out) > len(pts)
    with pytest.raises(ValueError, match="add-rings"):
        GTSampler(_without_rings(tmp_path), ("Car",), {"Car": 1}, skip_difficulty=(), rings=True)


def _without_rings(tmp_path):
    full = KITTIDataset(FIXTURE, fov_only=False, load_image=False)
    build_gt_database(full, tmp_path / "plain", tmp_path / "plain.pkl", log_every=0)
    return tmp_path / "plain.pkl"


def test_dataset_thins_training_scans_deterministically(tmp_path):
    aug = {"flip_prob": 0.0, "rot_range": (0, 0), "scale_range": (1, 1), "point_dropout_prob": 0.0}
    plain = KITTIDataset(FIXTURE, load_image=False, augment=True, augment_cfg=aug)
    thinned = KITTIDataset(FIXTURE, load_image=False, augment=True, augment_cfg=aug,
                           beam_sim={"prob": 1.0, "modes": ["rings_1_of_2"]})
    a, b = plain[(0, 0)], thinned[(0, 0)]
    assert b["points"].shape[1] == 4
    assert 0.3 * len(a["points"]) < len(b["points"]) < 0.7 * len(a["points"])
    assert np.array_equal(thinned[(0, 0)]["points"].numpy(), b["points"].numpy())      # (seed, epoch, frame)
    off = KITTIDataset(FIXTURE, load_image=False, augment=True, augment_cfg=aug, beam_sim={"prob": 0.0})
    assert off.beam_sim is None and np.array_equal(off[(0, 0)]["points"].numpy(), a["points"].numpy())
    with pytest.raises(ValueError, match="rings"):
        KITTIDataset(FIXTURE, load_image=False, augment=True, augment_cfg=aug, beam_sim={"prob": 0.5},
                     gt_sampler=GTSampler(_without_rings(tmp_path), ("Car",), {"Car": 1}, skip_difficulty=()))
