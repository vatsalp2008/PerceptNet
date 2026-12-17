"""nuScenes-style detection metrics (perceptnet/evaluation/nuscenes_metrics.py) on hand-made cases."""

import numpy as np
import pytest

from perceptnet.evaluation.nuscenes_metrics import nuscenes_eval, scale_iou, yaw_diff

CAR = np.array([10.0, 2.0, -0.8, 4.0, 1.8, 1.5, 0.3])


def gt(*boxes, names=None, points=None):
    boxes = np.array(boxes, dtype=float).reshape(-1, 7)
    names = names or ["Car"] * len(boxes)
    anno = {"name": np.array(names, dtype=object), "boxes_lidar": boxes}
    if points is not None:
        anno["num_points"] = np.array(points)
    return anno


def dt(*boxes, scores=None, names=None):
    boxes = np.array(boxes, dtype=float).reshape(-1, 7)
    return {"name": np.array(names or ["Car"] * len(boxes), dtype=object), "boxes_lidar": boxes,
            "score": np.array(scores if scores is not None else [0.9] * len(boxes), dtype=float)}


def car_result(gts, dts):
    return nuscenes_eval(gts, dts, ["Car", "Pedestrian", "Cyclist"])["classes"]["Car"]


def test_exact_boxes_score_full_ap_and_zero_errors():
    r = car_result([gt(CAR), gt(CAR + [5, 0, 0, 0, 0, 0, 0])], [dt(CAR), dt(CAR + [5, 0, 0, 0, 0, 0, 0])])
    assert r["mAP"] == pytest.approx(100.0)
    assert (r["ATE"], r["ASE"], r["AOE"]) == pytest.approx((0.0, 0.0, 0.0), abs=1e-9)
    assert r["num_gt"] == 2


def test_center_offset_matches_only_at_the_wider_thresholds():
    off = CAR + [1.5, 0, 0, 0, 0, 0, 0]                       # 1.5 m: within 2 and 4 m, not 0.5 and 1 m
    r = car_result([gt(CAR)], [dt(off)])
    assert r["AP"] == pytest.approx({"0.5": 0.0, "1": 0.0, "2": 100.0, "4": 100.0})
    assert r["mAP"] == pytest.approx(50.0)
    assert r["ATE"] == pytest.approx(1.5)


def test_size_and_heading_errors():
    longer = CAR.copy()
    longer[3] *= 2                                           # twice as long: IoU 1/2 once aligned
    turned = CAR + [0, 0, 0, 0, 0, 0, np.pi / 2]
    assert car_result([gt(CAR)], [dt(longer)])["ASE"] == pytest.approx(0.5)
    assert car_result([gt(CAR)], [dt(turned)])["AOE"] == pytest.approx(np.pi / 2)
    assert scale_iou([4, 2, 1], [2, 2, 1]) == pytest.approx(0.5)
    assert yaw_diff(3.1, -3.1) == pytest.approx(2 * np.pi - 6.2)   # across the +-pi seam


def test_false_positive_ranked_first_lowers_ap():
    # precision rises linearly from 0 to 0.5 over recall; nuScenes' AP: the mean of
    # max(p - 0.1, 0) / 0.9 over recall 0.11 .. 1.0 = 0.20, at every threshold
    fp = CAR + [20, 0, 0, 0, 0, 0, 0]
    r = car_result([gt(CAR)], [dt(fp, CAR, scores=[0.95, 0.9])])
    assert r["mAP"] == pytest.approx(20.0) and r["ATE"] == pytest.approx(0.0)


def test_unseen_and_out_of_range_objects_are_not_counted():
    far = CAR + [55, 0, 0, 0, 0, 0, 0]                        # beyond the 50 m car range
    r = car_result([gt(CAR, CAR + [0, 6, 0, 0, 0, 0, 0], far, points=[12, 0, 30])], [dt(CAR, far)])
    assert r["num_gt"] == 1 and r["mAP"] == pytest.approx(100.0)
    # a class with no ground truth left is left out of the summary
    res = nuscenes_eval([gt(CAR, points=[0])], [dt(CAR)], ["Car"])
    assert res["classes"] == {} and res["summary"]["mAP"] == 0.0


def test_missed_class_scores_zero_with_unit_errors():
    ped = np.array([8.0, -1.0, -0.9, 0.8, 0.6, 1.7, 0.0])
    res = nuscenes_eval([gt(CAR, ped, names=["Car", "Pedestrian"])], [dt(CAR)], ["Car", "Pedestrian"])
    p = res["classes"]["Pedestrian"]
    assert p["mAP"] == 0.0 and (p["ATE"], p["ASE"], p["AOE"]) == (1.0, 1.0, 1.0)
    assert res["summary"]["mAP"] == pytest.approx(50.0) and res["summary"]["mATE"] == pytest.approx(0.5)


def native(boxes, names, vel, attrs=None, points=None, racks=None):
    boxes = np.array(boxes, dtype=float).reshape(-1, 7)
    a = {"name": np.array(names, dtype=object), "boxes_lidar": boxes, "velocity": np.array(vel, dtype=float),
         "attributes": np.array(attrs or [""] * len(boxes), dtype=object),
         "num_points": np.array(points or [10] * len(boxes))}
    if racks is not None:
        a["bike_racks"] = np.array(racks, dtype=float).reshape(-1, 7)
    return a


def det(boxes, names, vel, scores=None):
    from perceptnet.evaluation.nuscenes_metrics import default_attribute

    boxes = np.array(boxes, dtype=float).reshape(-1, 7)
    return {"name": np.array(names, dtype=object), "boxes_lidar": boxes, "velocity": np.array(vel, dtype=float),
            "attribute": np.array([default_attribute(n, v) for n, v in zip(names, vel)], dtype=object),
            "score": np.array(scores or [0.9] * len(boxes))}


CONE = [5.0, 5.0, 0.4, 0.4, 0.4, 0.8, 0.0]
BARRIER = [8.0, -4.0, 0.5, 2.0, 0.5, 1.0, 0.0]


def test_velocity_attribute_errors_and_nds():
    from perceptnet.evaluation.nuscenes_metrics import NOT_MEASURED, default_attribute

    names = ["car", "traffic_cone", "barrier"]
    g = native([CAR, CONE, BARRIER], names, [[5.0, 0.0], [np.nan, np.nan], [np.nan, np.nan]],
               attrs=["vehicle.moving", "", ""])
    d = det([CAR, CONE, BARRIER], names, [[3.0, 0.0], [0.0, 0.0], [0.0, 0.0]])
    res = nuscenes_eval([g], [d], names)
    car = res["classes"]["car"]
    assert car["AVE"] == pytest.approx(2.0) and car["AAE"] == pytest.approx(0.0)   # 3 m/s vs 5: moving, right
    assert np.isnan(res["classes"]["traffic_cone"]["AVE"]) and np.isnan(res["classes"]["traffic_cone"]["AOE"])
    assert np.isnan(res["classes"]["barrier"]["AAE"]) and not np.isnan(res["classes"]["barrier"]["AOE"])
    assert NOT_MEASURED["traffic_cone"] == {"AOE", "AVE", "AAE"}
    s = res["summary"]
    assert s["mAP"] == pytest.approx(100.0) and s["mAVE"] == pytest.approx(2.0)        # cones/barriers skipped
    want = 100 * (5 * 1.0 + (1 - 0) + (1 - 0) + (1 - 0) + (1 - min(1, 2.0)) + (1 - 0)) / 10
    assert s["NDS"] == pytest.approx(want)
    # a slow car reads as parked, a wrong attribute costs 1
    slow = det([CAR], ["car"], [[0.1, 0.0]])
    assert default_attribute("car", [0.1, 0.0]) == "vehicle.parked"
    assert nuscenes_eval([native([CAR], ["car"], [[5.0, 0.0]], ["vehicle.moving"])], [slow],
                         ["car"])["classes"]["car"]["AAE"] == pytest.approx(1.0)
    # ground truth without a velocity is left out of AVE (devkit's NaN-aware running mean)
    nan_gt = native([CAR], ["car"], [[np.nan, np.nan]], ["vehicle.parked"])
    assert nuscenes_eval([nan_gt], [det([CAR], ["car"], [[9.0, 0.0]])], ["car"])["classes"]["car"]["AVE"] == 1.0


def test_two_wheelers_in_a_bicycle_rack_are_not_counted():
    bike = [3.0, 3.0, 0.5, 1.7, 0.6, 1.2, 0.0]
    rack = [3.0, 3.0, 0.5, 4.0, 2.0, 1.0, 0.0]
    g = native([bike], ["bicycle"], [[0.0, 0.0]], racks=[rack])
    assert nuscenes_eval([g], [det([bike], ["bicycle"], [[0.0, 0.0]])], ["bicycle"])["classes"] == {}
    g_free = native([bike], ["bicycle"], [[0.0, 0.0]], racks=[[30.0, 30.0, 0.5, 4.0, 2.0, 1.0, 0.0]])
    assert nuscenes_eval([g_free], [det([bike], ["bicycle"], [[0.0, 0.0]])],
                         ["bicycle"])["classes"]["bicycle"]["mAP"] == pytest.approx(100.0)


def test_native_class_ranges():
    far_cone = [0.0, 35.0, 0.4, 0.4, 0.4, 0.8, 0.0]          # cones count to 30 m
    res = nuscenes_eval([native([far_cone], ["traffic_cone"], [[0.0, 0.0]])],
                        [det([far_cone], ["traffic_cone"], [[0.0, 0.0]])], ["traffic_cone"])
    assert res["classes"] == {}
