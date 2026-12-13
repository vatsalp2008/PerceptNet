"""KITTI 3D MOT evaluation (AB3DMOT protocol) and ego-motion-compensated tracking."""

import numpy as np
import pytest

from perceptnet.data.kitti_tracking import oxts_to_poses
from perceptnet.evaluation.kitti_mot import errors_per_sequence, eval_kitti_mot, get_thresholds
from perceptnet.tracking.kalman_filter_3d import KalmanFilter3D
from perceptnet.tracking.tracker import Tracker

CAR = np.array([20.0, 0.0, -1.0, 4.0, 1.6, 1.5, 0.0])
BBOX = np.array([500.0, 150.0, 560.0, 220.0])          # 70 px tall: above the 25 px minimum


def gt_frame(rows, dontcare=()):
    """rows: (id, type, box, truncation, occlusion)."""
    rows = list(rows)
    n = len(rows) + len(dontcare)
    boxes = np.full((n, 7), np.nan)
    bbox = np.zeros((n, 4))
    for i, r in enumerate(rows):
        boxes[i] = r[2]
        bbox[i] = BBOX
    for j, d in enumerate(dontcare):
        bbox[len(rows) + j] = d
    return {"ids": np.array([r[0] for r in rows] + [-1] * len(dontcare), dtype=np.int64),
            "types": np.array([r[1] for r in rows] + ["dontcare"] * len(dontcare), dtype=object),
            "truncation": np.array([r[3] for r in rows] + [-1] * len(dontcare)),
            "occlusion": np.array([r[4] for r in rows] + [-1] * len(dontcare)),
            "bbox": bbox, "boxes": boxes}


def trk_frame(rows):
    """rows: (id, type, box, score[, bbox])."""
    rows = list(rows)
    return {"ids": np.array([r[0] for r in rows], dtype=np.int64),
            "types": np.array([r[1] for r in rows], dtype=object),
            "boxes": np.array([r[2] for r in rows], dtype=np.float64).reshape(-1, 7),
            "scores": np.array([r[3] for r in rows], dtype=np.float64),
            "bbox": np.array([r[4] if len(r) > 4 else BBOX for r in rows], dtype=np.float64).reshape(-1, 4)}


def shifted(dx):
    b = CAR.copy()
    b[0] += dx
    return b


def test_perfect_tracking_scores_one():
    # 3 cars x 100 frames: enough true positives to fill all 40 recall levels
    gt, trk = [], []
    for f in range(100):
        cars = [(k, "car", shifted(10.0 * k), 0, 0) for k in range(3)]
        gt.append(gt_frame(cars))
        trk.append(trk_frame([(k, "car", shifted(10.0 * k), 0.9) for k in range(3)]))
    m = eval_kitti_mot([gt], [trk], "car")
    assert m["MOTA"] == pytest.approx(1.0) and m["MOTP"] == pytest.approx(1.0)
    assert m["IDS"] == 0 and m["FRAG"] == 0 and m["FP"] == 0 and m["FN"] == 0 and m["num_gt"] == 300
    assert m["sAMOTA"] == pytest.approx(1.0) and m["MT"] == pytest.approx(1.0)


def test_id_switch_vs_fragmentation():
    gt = [gt_frame([(0, "car", CAR, 0, 0)]) for _ in range(10)]
    # tracked by id 1, then id 2 with no gap: one switch (and one fragmentation)
    trk = [trk_frame([(1 if f < 5 else 2, "car", CAR, 0.9)]) for f in range(10)]
    m = eval_kitti_mot([gt], [trk], "car")
    assert (m["IDS"], m["FRAG"], m["FN"], m["FP"]) == (1, 1, 0, 0)
    assert m["MOTA"] == pytest.approx(0.9)
    # lost for a frame, re-acquired under a new id: a fragmentation, not a switch (KITTI rule)
    trk = [trk_frame([] if f == 5 else [(1 if f < 5 else 2, "car", CAR, 0.9)]) for f in range(10)]
    m = eval_kitti_mot([gt], [trk], "car")
    assert (m["IDS"], m["FRAG"], m["FN"], m["FP"]) == (0, 1, 1, 0)


def test_ignore_rules():
    far = shifted(30.0)
    gt = [gt_frame([(0, "car", CAR, 0, 0),
                    (1, "car", far, 1, 0),                  # truncated: missing it is not a miss
                    (2, "van", shifted(-10.0), 0, 0)],      # neighbour class: matching it is not a hit
                   dontcare=[(0.0, 0.0, 100.0, 100.0)])]
    trk = [trk_frame([(5, "car", CAR, 0.9),
                      (6, "car", shifted(-10.0), 0.9),                                # on the van
                      (7, "car", shifted(50.0), 0.9, (10.0, 10.0, 60.0, 60.0)),       # inside DontCare
                      (8, "car", shifted(60.0), 0.9, (700.0, 200.0, 740.0, 220.0))])]  # 20 px tall
    m = eval_kitti_mot([gt], [trk], "car")
    assert (m["FP"], m["FN"], m["num_gt"]) == (0, 0, 1)
    assert m["MOTA"] == pytest.approx(1.0)
    # the same unmatched output outside any DontCare region and tall enough is a false positive
    trk[0]["bbox"][2] = BBOX
    assert eval_kitti_mot([gt], [trk], "car")["FP"] == 1


def test_iou_gate_and_class_filter():
    gt = [gt_frame([(0, "car", CAR, 0, 0), (1, "pedestrian", shifted(10.0), 0, 0)])]
    # 3D IoU of a car shifted by 2.5 m along its 4 m length is 0.23 < 0.25: miss + false positive
    trk = [trk_frame([(1, "car", shifted(2.5), 0.9)])]
    m = eval_kitti_mot([gt], [trk], "car")
    assert (m["FN"], m["FP"], m["num_gt"]) == (1, 1, 1)
    assert eval_kitti_mot([gt], [trk], "pedestrian")["FN"] == 1     # car output never matches a pedestrian


def test_score_sweep_drops_low_score_tracks():
    gt, trk = [], []
    for f in range(100):
        gt.append(gt_frame([(0, "car", CAR, 0, 0)]))
        trk.append(trk_frame([(1, "car", CAR, 0.9), (2, "car", shifted(40.0), 0.2)]))   # a ghost track
    m = eval_kitti_mot([gt], [trk], "car")
    assert m["MOTA"] == pytest.approx(1.0) and m["FP"] == 0 and m["best_threshold"] > 0.2
    # without the sweep (every track kept) the ghost costs one FP per frame
    assert m["AMOTA"] <= 1.0


def test_errors_per_sequence_add_up_to_the_pooled_counts():
    # sequence 0: two cars, one tracked and one missed; sequence 1: no car, a false positive in 10 frames
    gt0, trk0, gt1, trk1 = [], [], [], []
    for f in range(50):
        gt0.append(gt_frame([(0, "car", CAR, 0, 0), (1, "car", shifted(10.0), 0, 0)]))
        trk0.append(trk_frame([(0, "car", CAR, 0.9)]))
        gt1.append(gt_frame([]))
        trk1.append(trk_frame([(5, "car", shifted(30.0), 0.9)] if f < 10 else []))
    pooled = eval_kitti_mot([gt0, gt1], [trk0, trk1], "car")
    per = errors_per_sequence([gt0, gt1], [trk0, trk1], "car", pooled["best_threshold"])
    for k in ("num_gt", "TP", "FP", "FN", "IDS"):
        assert sum(e[k] for e in per) == pooled[k]
    assert per[1]["num_gt"] == 0 and per[1]["FP"] == 10 and pooled["MOTA"] == pytest.approx(0.4)
    assert eval_kitti_mot([gt1], [trk1], "car")["MOTA"] == float("-inf")   # undefined on its own


def test_get_thresholds_spans_recall():
    thr, rec = get_thresholds(np.linspace(1.0, 0.0, 400), 400)
    assert len(thr) == 40 and rec[0] == pytest.approx(0.025) and rec[-1] == pytest.approx(1.0)
    assert np.all(np.diff(thr) <= 0)


def test_kalman_transform_roundtrip():
    kf = KalmanFilter3D(np.array([10.0, 2.0, -1.0, 4.0, 1.6, 1.5, 0.3]))
    kf.x[7:10] = [1.0, 0.5, 0.0]
    x0, P0 = kf.x.copy(), kf.P.copy()
    yaw = 0.2
    T = np.eye(4)
    T[:3, :3] = [[np.cos(yaw), -np.sin(yaw), 0], [np.sin(yaw), np.cos(yaw), 0], [0, 0, 1]]
    T[:3, 3] = [-1.5, 0.3, 0.0]
    kf.transform(T)
    assert kf.x[6] == pytest.approx(0.5)
    assert np.allclose(kf.x[:3], T[:3, :3] @ x0[:3] + T[:3, 3])
    kf.transform(np.linalg.inv(T))
    assert np.allclose(kf.x, x0) and np.allclose(kf.P, P0)


def test_ego_motion_keeps_static_pedestrian_id():
    ped = np.array([20.0, 1.0, -1.0, 0.8, 0.6, 1.7, 0.0])
    step = np.eye(4)
    step[0, 3] = -1.5          # ego drives 1.5 m forward per frame: the world moves back

    def run(compensate):
        trk, ids = Tracker(iou_threshold=0.1, max_age=3, min_hits=1), []
        for f in range(10):
            box = ped.copy()
            box[0] -= 1.5 * f
            states = trk.update(box[None], np.ones(1), np.zeros(1, int),
                                ego_transform=step if (compensate and f) else None)
            ids.append(states[0].id)
        return ids

    assert len(set(run(True))) == 1
    assert len(set(run(False))) > 1        # sensor-frame tracking loses the 0.6 m-wide pedestrian


def test_oxts_poses():
    lat, lon = 49.0, 8.4
    row = np.zeros(30)
    row[:3] = lat, lon, 110.0
    rows = np.stack([row, row, row])
    rows[1, 5] = 0.1                                   # yaw +0.1 rad
    rows[2, 1] = lon + 1e-4                            # moved east
    poses = oxts_to_poses(rows)
    assert np.allclose(poses[0], np.eye(4))
    assert np.allclose(poses[1][:2, :2], [[np.cos(0.1), -np.sin(0.1)], [np.sin(0.1), np.cos(0.1)]])
    east = np.cos(np.radians(lat)) * 1e-4 * np.pi * 6378137.0 / 180.0          # ~7.3 m
    assert poses[2][0, 3] == pytest.approx(east) and abs(poses[2][1, 3]) < 1e-6


def test_scoring_kept_rows_equals_scoring_the_filtered_output():
    """errors_with_rows (prepare once, mask columns) gives errors_per_sequence of the filtered tracks."""
    from perceptnet.evaluation.kitti_mot import errors_with_rows, prepare_sequences

    rng = np.random.default_rng(0)
    gts, trks = [], []
    for s in range(3):
        gt, trk = [], []
        for f in range(40):
            gt.append(gt_frame([(0, "car", CAR, 0, 0), (1, "car", shifted(8.0), 0, 2 if f % 7 else 3),
                                (2, "van", shifted(-8.0), 0, 0)], dontcare=[np.array([0.0, 0.0, 100.0, 100.0])]))
            rows = [(10, "car", shifted(rng.normal(0, 0.3)), 0.8), (11, "car", shifted(8.0 + rng.normal(0, 0.5)), 0.4),
                    (12 + f // 10, "car", shifted(30.0), 0.3), (20, "van", shifted(-8.0), 0.6),
                    (30, "pedestrian", shifted(3.0), 0.7), (31, "car", shifted(50.0), 0.5, np.array([10.0, 10.0, 50.0, 60.0]))]
            trk.append(trk_frame(rows))
        gts.append(gt)
        trks.append(trk)
    masks = [[rng.random(len(fr["ids"])) < 0.6 for fr in seq] for seq in trks]
    filtered = [[{k: (np.asarray(v)[m] if len(np.asarray(v)) == len(m) else v) for k, v in fr.items()}
                 for fr, m in zip(seq, sm)] for seq, sm in zip(trks, masks)]
    prepared = prepare_sequences(gts, trks, "car")
    assert errors_with_rows(prepared, masks) == errors_per_sequence(gts, filtered, "car", -np.inf)
    everything = [[np.ones(len(fr["ids"]), dtype=bool) for fr in seq] for seq in trks]
    assert errors_with_rows(prepared, everything) == errors_per_sequence(gts, trks, "car", -np.inf)
