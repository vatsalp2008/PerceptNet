"""perceptnet.evaluation.bootstrap: per-frame counts reproduce the official AP, and the paired
drive-level bootstrap separates a better arm from an equal one."""

import numpy as np
import pytest

from perceptnet.evaluation.bootstrap import ap_from_counts, frame_statistics, paired_bootstrap
from perceptnet.evaluation.kitti_eval import kitti_eval


def synthetic(seed, frames=240, fp_rate=1.0, miss=0.2):
    """Frames with 3 cars each (fixed by ``seed``); detections = jittered matches (some missed) +
    false positives, drawn from their own stream so arms share the ground truth."""
    rng_gt = np.random.default_rng(seed)
    rng = np.random.default_rng([seed, int(fp_rate * 100), int(miss * 100)])
    gts, dts = [], []
    for _ in range(frames):
        centers = np.c_[rng_gt.uniform(5, 50, 3), rng_gt.uniform(-15, 15, 3), np.full(3, -1.0)]
        boxes = np.c_[centers, np.tile([3.9, 1.6, 1.56], (3, 1)), rng_gt.uniform(-np.pi, np.pi, 3)]
        bbox = np.tile([100.0, 100.0, 160.0, 160.0], (3, 1))
        gts.append({"name": np.array(["Car"] * 3), "bbox": bbox, "truncated": np.zeros(3), "occluded": np.zeros(3),
                    "boxes_lidar": boxes})
        keep = rng.random(3) > miss
        det = boxes[keep].copy()
        det[:, :2] += rng.normal(0, 0.15, (keep.sum(), 2))
        n_fp = rng.poisson(fp_rate)
        fp = np.c_[rng.uniform(5, 50, n_fp), rng.uniform(-15, 15, n_fp), np.full(n_fp, -1.0),
                   np.tile([3.9, 1.6, 1.56], (n_fp, 1)), np.zeros(n_fp)]
        all_boxes = np.r_[det, fp]
        scores = np.r_[rng.uniform(0.4, 1.0, len(det)), rng.uniform(0.0, 0.7, n_fp)]
        dts.append({"name": np.array(["Car"] * len(all_boxes)), "bbox": np.tile([100.0, 100.0, 160.0, 160.0],
                    (len(all_boxes), 1)), "score": scores, "boxes_lidar": all_boxes})
    return gts, dts


def test_counts_reproduce_the_official_ap():
    gts, dts = synthetic(0)
    official = kitti_eval(gts, dts, classes=("Car",), metrics=("3d",))["3d"]["Car"]["moderate"]["R40"]
    s = frame_statistics(gts, dts, "Car")
    approx = ap_from_counts(s["tp"].sum(0), s["fp"].sum(0), s["num_gt"].sum())
    assert official > 30 and approx == pytest.approx(official, abs=1e-9)
    assert s["tp"].shape == (len(gts), len(s["thresholds"]))


def test_paired_bootstrap_on_equal_and_better_arms():
    gts, dts = synthetic(1)
    _, better = synthetic(1, fp_rate=0.2, miss=0.05)                 # same frames, cleaner detections
    drives = np.repeat(np.arange(24), 10)                              # 24 drives of 10 frames
    a = [frame_statistics(gts, dts, "Car")]
    same = paired_bootstrap(a, a, drives, n=200)
    assert same["diff"] == 0 and same["ci_low"] == 0 and same["ci_high"] == 0
    b = [frame_statistics(gts, better, "Car")]
    res = paired_bootstrap(a, b, drives, n=200)
    assert res["diff"] > 5 and res["ci_low"] > 0                       # the interval excludes zero
    with pytest.raises(Exception):
        paired_bootstrap(a, b, drives[:10], n=10)                     # groups must cover every frame


def test_compare_arms_end_to_end(tmp_path):
    import importlib.util
    import json
    import pickle
    from pathlib import Path

    gts, dts = synthetic(2)
    _, better = synthetic(2, fp_rate=0.2, miss=0.05)
    ids = [f"{i:06d}" for i in range(len(gts))]
    for name, dt in (("a", dts), ("b", better)):
        with open(tmp_path / f"{name}.pkl", "wb") as f:
            pickle.dump({"frame_ids": ids, "classes": ("Car",), "modalities": {"lidar_only": {"gt": gts, "dt": dt}}}, f)
    mapping = tmp_path / "mapping"
    mapping.mkdir()
    (mapping / "train_mapping.txt").write_text("".join(f"2011_09_26 2011_09_26_drive_{i // 10:04d}_sync {i:010d}\n"
                                                       for i in range(len(ids))))
    (mapping / "train_rand.txt").write_text(",".join(str(i + 1) for i in range(len(ids))))
    spec = importlib.util.spec_from_file_location("compare_arms", Path(__file__).resolve().parent.parent / "scripts" / "compare_arms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(["--a", str(tmp_path / "a.pkl"), "--b", str(tmp_path / "b.pkl"), "--mapping", str(mapping),
              "--resamples", "100", "--min-gain", "mAP=1.0", "--out", str(tmp_path / "cmp.json")])
    report = json.loads((tmp_path / "cmp.json").read_text())
    assert report["adopt"] and report["drives"] == 24 and report["results"]["mAP"]["ci_low"] > 0
    # two modalities of the same runs: the same comparison, read from one file
    with open(tmp_path / "both.pkl", "wb") as f:
        pickle.dump({"frame_ids": ids, "classes": ("Car",),
                     "modalities": {"lidar_only": {"gt": gts, "dt": dts}, "fusion": {"gt": gts, "dt": better}}}, f)
    mod.main(["--a", str(tmp_path / "both.pkl"), "--b", str(tmp_path / "both.pkl"), "--modality-a", "lidar_only",
              "--modality-b", "fusion", "--mapping", str(mapping), "--resamples", "100", "--out", str(tmp_path / "m.json")])
    within = json.loads((tmp_path / "m.json").read_text())
    assert within["modality_b"] == "fusion" and within["results"]["mAP"]["diff"] == report["results"]["mAP"]["diff"]


def test_compare_arms_rule_for_a_named_class():
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("compare_arms", Path(__file__).resolve().parent.parent / "scripts" / "compare_arms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    classes = ("Car", "Pedestrian", "Cyclist")

    def res(ped_diff, ped_low):
        r = {c: {"diff": 0.0, "ci_low": 0.0} for c in classes}
        r["Pedestrian"] = {"diff": ped_diff, "ci_low": ped_low}
        r["mAP"] = {"diff": ped_diff / 3, "ci_low": ped_low / 3}
        return r

    gain = {"mAP": 0.0, "Pedestrian": 1.0}
    assert mod.decide(res(3.0, 0.4), classes, gain)[0]           # A7's rule: pedestrians +3, interval above 0
    assert not mod.decide(res(3.0, -0.2), classes, gain)[0]      # the interval reaches zero
    assert not mod.decide(res(0.8, 0.1), classes, gain)[0]       # firm, but below the minimum gain
    assert not mod.decide(res(3.0, 0.4), classes, {"mAP": 1.5})[0]   # B1-style mAP rule: +1.0 mAP is short
    with pytest.raises(SystemExit):
        mod.decide(res(3.0, 0.4), classes, {"mAP": 0.0, "Truck": 1.0})


def test_compare_arms_rule_with_a8s_thresholds():
    """A8: pedestrians +1.5 with the interval above zero, mAP only not lower (no interval), and
    every class may fall at most 1.0."""
    import importlib.util
    from pathlib import Path

    spec = importlib.util.spec_from_file_location("compare_arms", Path(__file__).resolve().parent.parent / "scripts" / "compare_arms.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    classes = ("Car", "Pedestrian", "Cyclist")

    def res(car, ped, ped_low, cyc, map_low):
        return {"Car": {"diff": car, "ci_low": car - 1}, "Pedestrian": {"diff": ped, "ci_low": ped_low},
                "Cyclist": {"diff": cyc, "ci_low": cyc - 1}, "mAP": {"diff": (car + ped + cyc) / 3, "ci_low": map_low}}

    gain, drop = {"mAP": 0.0, "Pedestrian": 1.5}, {"Car": 1.0, "Pedestrian": 1.0, "Cyclist": 1.0}
    a8 = dict(thresholds=drop, map_interval=False)
    assert mod.decide(res(-0.8, 3.0, 0.5, 0.0, -0.4), classes, gain, **a8)[0]       # mAP interval may reach zero
    assert not mod.decide(res(-0.8, 3.0, 0.5, 0.0, -0.4), classes, gain)[0]         # ADR-009's: Car past 0.5, interval
    assert not mod.decide(res(0.0, 3.0, 0.5, -1.2, -0.4), classes, gain, **a8)[0]   # Cyclist past 1.0
    assert mod.decide(res(0.0, 3.0, 0.5, -0.9, -0.4), classes, gain, **a8)[0]       # (ADR-009 would allow 1.5)
    assert not mod.decide(res(0.0, 1.4, 0.5, 0.0, 0.1), classes, gain, **a8)[0]     # pedestrians short of 1.5
    assert not mod.decide(res(-1.0, 1.6, 0.2, -1.0, -0.4), classes, gain, **a8)[0]  # mAP falls (-0.13)
