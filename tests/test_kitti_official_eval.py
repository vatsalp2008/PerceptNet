"""Official-protocol KITTI evaluation: difficulty, ignore rules, R11/R40 sampling."""

import numpy as np
import pytest

from perceptnet.evaluation.kitti_eval import DIFFICULTIES, format_kitti_results, kitti_eval


def lidar_box(x, y=0.0, dims=(3.9, 1.6, 1.56)):
    return [x, y, -1.0, *dims, 0.0]


def gt_frame(names, xs, heights=None, occ=None, trunc=None):
    n = len(names)
    heights = heights if heights is not None else [60.0] * n
    bbox = np.array([[100.0, 100.0, 150.0, 100.0 + h] for h in heights]).reshape(-1, 4)
    boxes = np.array([lidar_box(x) if name != "DontCare" else [np.nan] * 7 for name, x in zip(names, xs)])
    return {"name": np.array(names, dtype=object), "bbox": bbox,
            "truncated": np.array(trunc if trunc is not None else [0.0] * n),
            "occluded": np.array(occ if occ is not None else [0] * n),
            "boxes_lidar": boxes.reshape(-1, 7)}


def dt_frame(names, xs, scores, heights=None):
    n = len(names)
    heights = heights if heights is not None else [60.0] * n
    return {"name": np.array(names, dtype=object),
            "bbox": np.array([[100.0, 100.0, 150.0, 100.0 + h] for h in heights]).reshape(-1, 4),
            "score": np.array(scores, dtype=float),
            "boxes_lidar": np.array([lidar_box(x) for x in xs]).reshape(-1, 7)}


def many_frames(n=60, fp_every=None):
    gts, dts = [], []
    for i in range(n):
        gts.append(gt_frame(["Car"], [10.0]))
        names, xs, scores = ["Car"], [10.0], [0.5 + 0.4 * i / n]
        if fp_every and i % fp_every == 0:
            names, xs, scores = names + ["Car"], xs + [40.0], scores + [0.99]
        dts.append(dt_frame(names, xs, scores))
    return gts, dts


@pytest.mark.parametrize("interp", ["official", "exact"])
def test_perfect_detections_score_100(interp):
    gts, dts = many_frames()
    res = kitti_eval(gts, dts, classes=["Car"], interpolation=interp)
    for metric in ("bev", "3d"):
        for d in DIFFICULTIES:
            assert res[metric]["Car"][d]["R40"] == pytest.approx(100.0)
            assert res[metric]["Car"][d]["R11"] == pytest.approx(100.0)


def test_official_and_exact_agree_on_large_sets():
    gts, dts = many_frames(n=200, fp_every=4)
    off = kitti_eval(gts, dts, classes=["Car"], metrics=("3d",))["3d"]["Car"]["moderate"]["R40"]
    ex = kitti_eval(gts, dts, classes=["Car"], metrics=("3d",), interpolation="exact")["3d"]["Car"]["moderate"]["R40"]
    assert 30 < ex < 100 and abs(off - ex) < 2.0


def test_official_sampling_underreports_tiny_sets(capsys):
    gts, dts = many_frames(n=3)
    off = kitti_eval(gts, dts, classes=["Car"], metrics=("3d",))["3d"]["Car"]["moderate"]["R40"]
    assert off < 20 and "use interpolation='exact'" in capsys.readouterr().out
    ex = kitti_eval(gts, dts, classes=["Car"], metrics=("3d",), interpolation="exact")
    assert ex["3d"]["Car"]["moderate"]["R40"] == pytest.approx(100.0)


def test_detection_on_van_is_ignored_not_false_positive():
    gts = [gt_frame(["Car", "Van"], [10.0, 30.0]) for _ in range(5)]
    dts = [dt_frame(["Car", "Car"], [10.0, 30.0], [0.6, 0.9]) for _ in range(5)]
    res = kitti_eval(gts, dts, classes=["Car"], metrics=("3d",), interpolation="exact")
    assert res["3d"]["Car"]["moderate"]["R40"] == pytest.approx(100.0)
    assert res["3d"]["Car"]["moderate"]["num_gt"] == 5


def test_hard_object_ignored_in_easy_counted_in_hard():
    gts = [gt_frame(["Car", "Car"], [10.0, 30.0], occ=[0, 2]) for _ in range(4)]
    dts = [dt_frame(["Car"], [10.0], [0.9]) for _ in range(4)]           # misses the occluded car
    res = kitti_eval(gts, dts, classes=["Car"], metrics=("3d",), interpolation="exact")["3d"]["Car"]
    assert res["easy"]["num_gt"] == 4 and res["easy"]["R40"] == pytest.approx(100.0)
    assert res["hard"]["num_gt"] == 8 and res["hard"]["R40"] < 60


def test_tiny_detection_ignored():
    gts = [gt_frame(["Car"], [10.0]) for _ in range(4)]
    dts = [dt_frame(["Car", "Car"], [10.0, 40.0], [0.6, 0.9], heights=[60.0, 10.0]) for _ in range(4)]
    res = kitti_eval(gts, dts, classes=["Car"], metrics=("3d",), interpolation="exact")
    assert res["3d"]["Car"]["easy"]["R40"] == pytest.approx(100.0)       # 10 px tall FP ignored


def test_dontcare_rows_have_no_3d_box_and_do_not_crash():
    gts = [gt_frame(["Car", "DontCare"], [10.0, 0.0]) for _ in range(3)]
    dts = [dt_frame(["Car"], [10.0], [0.9]) for _ in range(3)]
    res = kitti_eval(gts, dts, classes=["Car", "Pedestrian"], interpolation="exact")
    assert res["3d"]["Car"]["moderate"]["R40"] == pytest.approx(100.0)
    assert res["3d"]["Pedestrian"]["moderate"]["num_gt"] == 0


def test_format_kitti_results_has_rows():
    gts, dts = many_frames(n=5)
    table = format_kitti_results(kitti_eval(gts, dts, classes=["Car"], interpolation="exact"))
    assert "| 3D | Car |" in table and "mAP (Mod.)" in table


def test_2d_metric_and_dontcare_suppression():
    gts, dts = [], []
    for _ in range(5):
        g = gt_frame(["Car", "DontCare"], [10.0, 0.0])
        g["bbox"] = np.array([[100.0, 100.0, 200.0, 160.0], [400.0, 100.0, 500.0, 200.0]])
        gts.append(g)
        dts.append({"name": np.array(["Car", "Car"], dtype=object),
                    "bbox": np.array([[100.0, 100.0, 200.0, 160.0], [410.0, 110.0, 490.0, 190.0]]),
                    "score": np.array([0.6, 0.9]), "boxes_lidar": np.full((2, 7), np.nan)})
    res = kitti_eval(gts, dts, classes=["Car"], metrics=("2d",), interpolation="exact")
    assert res["2d"]["Car"]["moderate"]["R40"] == pytest.approx(100.0)   # FP inside DontCare ignored
    for d in dts:
        d["bbox"][1] = [700.0, 100.0, 780.0, 180.0]                       # now outside -> real FP
    res = kitti_eval(gts, dts, classes=["Car"], metrics=("2d",), interpolation="exact")
    assert res["2d"]["Car"]["moderate"]["R40"] < 60


def test_camera_frame_boxes_are_intersected_when_present():
    """With camera-frame boxes on both sides the evaluator intersects those, as the devkit
    does; the LiDAR-frame boxes are then not used at all."""
    gts, dts = many_frames(n=60)
    for g, d in zip(gts, dts):
        # camera-frame label rows [x, y (bottom), z, l, w, h, ry] that match exactly
        g["boxes_camera"] = np.array([[1.0, 1.7, 10.0, 3.9, 1.6, 1.56, 0.3]] * len(g["name"]))
        d["boxes_camera"] = g["boxes_camera"][:1].repeat(len(d["name"]), axis=0)
        d["boxes_lidar"] = d["boxes_lidar"] + np.array([5.0, 0, 0, 0, 0, 0, 0])   # far off: unused
    res = kitti_eval(gts, dts, classes=["Car"], metrics=("bev", "3d"))
    assert res["3d"]["Car"]["moderate"]["R40"] == pytest.approx(100.0)
    for d in dts:
        del d["boxes_camera"]                                    # falls back to the LiDAR boxes
    assert kitti_eval(gts, dts, classes=["Car"], metrics=("3d",))["3d"]["Car"]["moderate"]["R40"] == 0.0


def test_camera_frame_map_is_rigid_and_matches_the_lidar_convention():
    from perceptnet.evaluation.kitti_eval import camera_boxes_upright
    from perceptnet.geometry.iou import iou_3d

    cam = np.array([[2.0, 1.65, 20.0, 4.0, 1.7, 1.5, 0.4], [2.3, 1.60, 20.2, 3.8, 1.6, 1.4, 0.5]])
    up = camera_boxes_upright(cam)
    # KITTI's LiDAR convention: x forward = camera z, y left = -camera x, yaw = -ry - pi/2,
    # z of the box center = height above the bottom face
    np.testing.assert_allclose(up[0], [20.0, -2.0, -1.65 + 0.75, 4.0, 1.7, 1.5, -0.4 - np.pi / 2])
    # a rigid motion of both boxes leaves their IoU unchanged
    shifted = cam + np.array([3.0, -0.5, 7.0, 0, 0, 0, 0])
    assert iou_3d(up[:1], up[1:])[0, 0] == pytest.approx(iou_3d(camera_boxes_upright(shifted[:1]),
                                                                camera_boxes_upright(shifted[1:]))[0, 0])
