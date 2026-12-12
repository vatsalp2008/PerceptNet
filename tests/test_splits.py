"""Held-out drive splits (ADR-009): the generator's guarantees on a synthetic mapping, and the
committed dev / train_core files partitioning the train split."""

import random
from collections import Counter

import pytest

from perceptnet.data.drive_split import (
    drive_date,
    drive_statistics,
    load_frame_drives,
    select_drives,
    shares,
)
from perceptnet.data.kitti_dataset import SPLITS_DIR, read_split


def synthetic(n_drives=30, seed=0):
    """Frame ids, their drives, and per-frame objects over three recording dates."""
    rng = random.Random(seed)
    dates = ["2011_09_26", "2011_09_28", "2011_10_03"]
    frame_drives, objects, ids = [], {}, []
    for d in range(n_drives):
        drive = f"{dates[d % 3]}_drive_{d:04d}_sync"
        for _ in range(rng.randint(10, 60)):
            fid = f"{len(frame_drives):06d}"
            frame_drives.append(drive)
            ids.append(fid)
            objs = [("Car", rng.uniform(15, 90), rng.randint(0, 2), rng.random() * 0.5)
                    for _ in range(rng.randint(0, 6))]
            if rng.random() < 0.3:
                objs += [("Pedestrian", rng.uniform(20, 80), 0, 0.0)] * rng.randint(1, 3)
            if rng.random() < 0.1:
                objs.append(("Cyclist", rng.uniform(20, 80), 1, 0.1))
            objects[fid] = objs
    return ids, frame_drives, objects


def test_load_frame_drives_follows_the_random_order(tmp_path):
    (tmp_path / "train_mapping.txt").write_text(
        "2011_09_26 2011_09_26_drive_0001_sync 0000000000\n"
        "2011_09_26 2011_09_26_drive_0002_sync 0000000010\n"
        "2011_09_28 2011_09_28_drive_0003_sync 0000000020\n")
    (tmp_path / "train_rand.txt").write_text("3,1,2")
    assert load_frame_drives(tmp_path) == [
        "2011_09_28_drive_0003_sync", "2011_09_26_drive_0001_sync", "2011_09_26_drive_0002_sync"]


def test_moderate_objects_are_counted_per_class():
    stats = drive_statistics(["000000", "000001"], ["a", "a"],
                             {"000000": [("Car", 30.0, 1, 0.2), ("Car", 20.0, 0, 0.0)],
                              "000001": [("Cyclist", 40.0, 2, 0.0), ("Van", 50.0, 0, 0.0)]})
    assert stats["a"] == Counter({"frames": 2, "Car": 2, "mod_Car": 1, "Cyclist": 1})


def test_selection_meets_the_constraints_and_is_deterministic():
    ids, frame_drives, objects = synthetic()
    stats = drive_statistics(ids, frame_drives, objects)
    chosen = select_drives(stats, fraction=0.2, tolerance=0.03, seed=0, restarts=20)
    assert chosen == select_drives(stats, fraction=0.2, tolerance=0.03, seed=0, restarts=20)
    share = shares(stats, chosen)
    assert abs(share["frames"] - 0.2) <= 0.03
    assert {drive_date(d) for d in chosen} == {drive_date(d) for d in stats}   # every date represented
    assert all(abs(share[k] - 0.2) < 0.08 for k in ("Car", "Pedestrian"))


def test_minimum_counts_and_preferred_drives():
    ids, frame_drives, objects = synthetic(seed=1)
    stats = drive_statistics(ids, frame_drives, objects)
    need = int(0.2 * sum(c["mod_Pedestrian"] for c in stats.values()))
    chosen = select_drives(stats, fraction=0.2, tolerance=0.03, seed=0, restarts=20,
                           min_counts={"mod_Pedestrian": need})
    assert sum(stats[d]["mod_Pedestrian"] for d in chosen) >= need
    small = min(stats, key=lambda d: stats[d]["frames"])            # one cheap drive to prefer
    preferred = select_drives(stats, fraction=0.2, tolerance=0.03, seed=0, restarts=20,
                              prefer=[small], prefer_weight=1.0)
    assert small in preferred


def test_impossible_constraints_raise():
    ids, frame_drives, objects = synthetic(n_drives=6)
    stats = drive_statistics(ids, frame_drives, objects)
    with pytest.raises(RuntimeError):
        select_drives(stats, fraction=0.2, tolerance=0.01, restarts=5, min_counts={"mod_Cyclist": 10 ** 6})


@pytest.mark.skipif(not (SPLITS_DIR / "dev.txt").exists(), reason="dev split not generated yet")
def test_committed_dev_split_partitions_train():
    train, val = set(read_split("train")), set(read_split("val"))
    dev, core = read_split("dev"), read_split("train_core")
    assert len(dev) == len(set(dev)) and len(core) == len(set(core))
    assert set(dev) | set(core) == train and not set(dev) & set(core)
    assert not set(dev) & val
    assert 0.18 <= len(dev) / len(train) <= 0.22


def test_folds_are_drive_disjoint_halves_and_deterministic():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("make_folds", Path(__file__).resolve().parent.parent / "scripts" /
                                                  "make_folds.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    ids, frame_drives, objects = synthetic(n_drives=40)
    f0, f1, stats, chosen = mod.make_folds(ids, frame_drives, objects, seed=0, tolerance=0.05, restarts=30)
    assert set(f0) | set(f1) == set(ids) and not set(f0) & set(f1)
    assert not {frame_drives[int(i)] for i in f0} & {frame_drives[int(i)] for i in f1}    # no drive in both
    assert 0.45 <= len(f0) / len(ids) <= 0.55
    assert abs(shares(stats, chosen)["Cyclist"] - 0.5) < 0.15
    assert mod.make_folds(ids, frame_drives, objects, seed=0, tolerance=0.05, restarts=30)[0] == f0


@pytest.mark.parametrize("split", ["train_core", "train"])
def test_committed_folds_partition_their_split(split):
    if not (SPLITS_DIR / f"{split}_fold0.txt").exists():
        pytest.skip(f"{split} folds not generated yet")
    whole = set(read_split(split))
    f0, f1 = set(read_split(f"{split}_fold0")), set(read_split(f"{split}_fold1"))
    assert f0 | f1 == whole and not f0 & f1
