"""nuScenes detection metrics (Caesar et al., CVPR 2020) on KITTI-style annotation dicts.

nuScenes matches a detection to the nearest unmatched ground-truth box of its class by the
distance between their centers on the ground plane, not by box overlap, at four thresholds
(0.5, 1, 2 and 4 m), and averages AP over them: a box in the right place counts even when its
size or heading is off. The true-positive errors at 2 m then separate what overlap-based AP
folds together:

- ATE: center distance on the ground plane (m)
- ASE: 1 - IoU of the two boxes after aligning their centers and headings (size alone)
- AOE: heading difference (rad)

The computation follows the nuScenes devkit (``nuscenes/eval/detection/algo.py``): precision
is sampled at 101 recall points, AP is its mean above 10% recall after subtracting 10%
precision (and rescaling), and each TP error is the running mean of the matches' errors,
averaged over the recall range reached above 10% (1.0 if none is). Ground truth with no LiDAR
or radar point is not counted (``num_points``, where the annotation has it), and neither
ground truth nor detections beyond a class's range (car 50 m, pedestrian and bicycle 40 m;
measured here from the LiDAR instead of the ego vehicle's origin, about a meter behind it).

For the KITTI model's transfer test this runs on KITTI's three classes (Cyclist being a bicycle
with a rider) in the front camera's view, without velocity or attribute errors: that detector
predicts neither, so NDS is not computed.

For the native nuScenes model (ADR-013) it is the official detection benchmark:

- the 10 detection classes at their official ranges, measured from the ego vehicle's origin (the
  native frame's origin);
- with velocities in both ground truth and detections, two more TP errors: AVE, the velocity
  difference on the ground plane (m/s), and AAE, 1 - attribute accuracy. Ground truth without a
  velocity or an attribute is left out of those errors (the devkit's NaN-aware running mean). As
  the devkit does, traffic cones get no AOE, AVE or AAE, and barriers no AVE or AAE;
- the nuScenes Detection Score, NDS = (5 mAP + sum over the five TP errors of (1 - min(1, error)))
  / 10, with mAP as a fraction;
- bicycles and motorcycles inside a bicycle rack are left out (ground truth and detections), as
  the devkit's ``filter_eval_boxes`` does, when the ground truth lists the racks (``bike_racks``);
- with the frame's ``ego_rotation`` in the ground truth (the vehicle frame's orientation in the
  world), ranges and center distances are measured on the world's ground plane, as the devkit
  does: on a slope the vehicle frame's x-y plane tilts, which moves boxes near a range limit;
- barriers' heading error uses a period of pi (a barrier looks the same from both ends), as the
  devkit's.

Detections' attributes are not predicted by a network: :func:`default_attribute` derives them from
the class and the predicted speed, as mmdetection3d does.
"""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import numpy as np

DIST_THRESHOLDS = (0.5, 1.0, 2.0, 4.0)      # m, center distance on the ground plane
TP_DIST = 2.0                                # threshold at which the TP errors are measured
MIN_RECALL = 0.1
MIN_PRECISION = 0.1
N_RECALL = 101
CLASS_RANGE = {"Car": 50.0, "Pedestrian": 40.0, "Cyclist": 40.0,   # nuScenes' car / pedestrian / bicycle
               # the devkit's detection classes (detection_cvpr_2019 class_range)
               "car": 50.0, "truck": 50.0, "bus": 50.0, "trailer": 50.0, "construction_vehicle": 50.0,
               "pedestrian": 40.0, "motorcycle": 40.0, "bicycle": 40.0, "traffic_cone": 30.0, "barrier": 30.0}
TP_ERRORS = {"ATE": "trans_err", "ASE": "scale_err", "AOE": "orient_err"}
MOTION_ERRORS = {"AVE": "vel_err", "AAE": "attr_err"}
# TP errors the devkit does not compute for a class (DetectionEval.evaluate)
NOT_MEASURED = {"traffic_cone": {"AOE", "AVE", "AAE"}, "barrier": {"AVE", "AAE"}}
TWO_WHEELERS = {"bicycle", "motorcycle"}
MEAN_AP_WEIGHT = 5
MOVING_SPEED = 0.2                           # m/s: above it a detection's attribute is "moving"


def default_attribute(name: str, velocity) -> str:
    """A detection's attribute from its class and predicted speed (mmdetection3d's rule)."""
    speed = float(np.hypot(*np.asarray(velocity, dtype=float)[:2])) if velocity is not None else 0.0
    if speed > MOVING_SPEED:
        if name in ("car", "construction_vehicle", "bus", "truck", "trailer"):
            return "vehicle.moving"
        if name in TWO_WHEELERS:
            return "cycle.with_rider"
        return {"pedestrian": "pedestrian.moving"}.get(name, "")
    return {"car": "vehicle.parked", "truck": "vehicle.parked", "trailer": "vehicle.parked",
            "construction_vehicle": "vehicle.parked", "bus": "vehicle.stopped", "pedestrian": "pedestrian.standing",
            "bicycle": "cycle.without_rider", "motorcycle": "cycle.without_rider"}.get(name, "")


def scale_iou(size_a, size_b) -> float:
    """IoU of two boxes with the same center and heading: their sizes alone."""
    a, b = np.asarray(size_a, dtype=float), np.asarray(size_b, dtype=float)
    inter = float(np.prod(np.minimum(a, b)))
    return inter / (float(np.prod(a)) + float(np.prod(b)) - inter)


def yaw_diff(yaw_a: float, yaw_b: float, period: float = 2 * np.pi) -> float:
    """Smallest absolute heading difference (rad), as nuScenes' ``angle_diff``."""
    diff = (yaw_a - yaw_b + period / 2) % period - period / 2
    if diff > np.pi:
        diff -= 2 * np.pi
    return abs(float(diff))


def _cummean(x: np.ndarray) -> np.ndarray:
    """Running mean that skips NaN (the devkit's ``cummean``): all NaN gives ones."""
    x = np.asarray(x, dtype=float)
    if len(x) and np.isnan(x).all():
        return np.ones(len(x))
    sums, counts = np.nancumsum(x), np.cumsum(~np.isnan(x))
    return np.divide(sums, counts, out=np.zeros_like(sums), where=counts != 0)


def _in_racks(boxes: np.ndarray, racks) -> np.ndarray:
    """Which boxes' ground-plane centers lie inside any bicycle-rack box."""
    if racks is None or len(boxes) == 0 or len(racks) == 0:
        return np.zeros(len(boxes), dtype=bool)
    racks = np.asarray(racks, dtype=float).reshape(-1, 7)
    inside = np.zeros(len(boxes), dtype=bool)
    for r in racks:
        dx, dy = boxes[:, 0] - r[0], boxes[:, 1] - r[1]
        c, s = np.cos(-r[6]), np.sin(-r[6])
        lx, ly = dx * c - dy * s, dx * s + dy * c
        inside |= (np.abs(lx) <= r[3] / 2) & (np.abs(ly) <= r[4] / 2) & (np.abs(boxes[:, 2] - r[2]) <= r[5] / 2)
    return inside


def _ground_xy(boxes: np.ndarray, rotation=None) -> np.ndarray:
    """Box centers' x, y on the world's ground plane (the devkit's), relative to the vehicle: the
    vehicle-frame centers rotated by the frame's orientation, or as they are without one."""
    if rotation is None or len(boxes) == 0:
        return boxes[:, :2]
    return boxes[:, :3] @ np.asarray(rotation, dtype=float)[:2].T


def _in_range(boxes: np.ndarray, cls: str, rotation=None) -> np.ndarray:
    xy = _ground_xy(boxes, rotation)
    return np.hypot(xy[:, 0], xy[:, 1]) < CLASS_RANGE.get(cls, np.inf)       # strict, as the devkit


def accumulate(gt_annos: Sequence[dict], dt_annos: Sequence[dict], cls: str, dist_th: float,
               motion: bool = False) -> Optional[dict]:
    """Precision, confidence and TP errors at ``N_RECALL`` recall points for one class at one
    distance threshold; ``None`` if the class has no ground truth to count. ``motion``: also the
    velocity and attribute errors (annotations then carry ``velocity``; ground truth ``attributes``,
    detections ``attribute``)."""
    gts, gt_xy, gt_vel, gt_attr = [], [], [], []
    for g in gt_annos:
        keep = np.asarray(g["name"]) == cls
        if "num_points" in g:
            keep &= np.asarray(g["num_points"]) > 0
        boxes = np.asarray(g["boxes_lidar"], dtype=float).reshape(-1, 7)
        rot = g.get("ego_rotation")
        keep &= _in_range(boxes, cls, rot)
        if cls in TWO_WHEELERS:
            keep &= ~_in_racks(boxes, g.get("bike_racks"))
        gts.append(boxes[keep])
        gt_xy.append(_ground_xy(boxes[keep], rot))
        if motion:
            gt_vel.append(np.asarray(g["velocity"], dtype=float).reshape(-1, 2)[keep])
            gt_attr.append(np.asarray(g["attributes"], dtype=object)[keep])
    npos = sum(len(b) for b in gts)
    if npos == 0:
        return None
    preds = []                                   # (score, frame, box, velocity, attribute), highest score first
    for i, d in enumerate(dt_annos):
        keep = np.asarray(d["name"]) == cls
        boxes = np.asarray(d["boxes_lidar"], dtype=float).reshape(-1, 7)
        keep &= _in_range(boxes, cls, gt_annos[i].get("ego_rotation"))
        if cls in TWO_WHEELERS:
            keep &= ~_in_racks(boxes, gt_annos[i].get("bike_racks"))
        scores = np.asarray(d["score"], dtype=float)[keep]
        vel = np.asarray(d["velocity"], dtype=float).reshape(-1, 2)[keep] if motion else [None] * int(keep.sum())
        attr = np.asarray(d["attribute"], dtype=object)[keep] if motion else [None] * int(keep.sum())
        preds += [(float(s), i, b, v, a) for s, b, v, a in zip(scores, boxes[keep], vel, attr)]
    preds.sort(key=lambda p: -p[0])

    taken = [np.zeros(len(b), dtype=bool) for b in gts]
    is_tp, conf = [], []
    errors = {k: [] for k in (*TP_ERRORS.values(), *(MOTION_ERRORS.values() if motion else ()))}
    match_conf = []
    for score, i, box, vel, attr in preds:
        j = -1
        if len(gts[i]):
            xy = _ground_xy(box[None], gt_annos[i].get("ego_rotation"))[0]
            dist = np.hypot(gt_xy[i][:, 0] - xy[0], gt_xy[i][:, 1] - xy[1])
            dist[taken[i]] = np.inf
            k = int(np.argmin(dist))
            if dist[k] < dist_th:
                j = k
        is_tp.append(j >= 0)
        conf.append(score)
        if j >= 0:
            taken[i][j] = True
            gt = gts[i][j]
            errors["trans_err"].append(float(dist[j]))
            errors["scale_err"].append(1.0 - scale_iou(gt[3:6], box[3:6]))
            errors["orient_err"].append(yaw_diff(gt[6], box[6], np.pi if cls == "barrier" else 2 * np.pi))
            if motion:
                errors["vel_err"].append(float(np.hypot(*(gt_vel[i][j] - vel))))   # NaN without a velocity
                want = str(gt_attr[i][j] or "")
                errors["attr_err"].append(np.nan if not want else 1.0 - float(want == str(attr)))
            match_conf.append(score)
    if not match_conf:                           # nuScenes' "no predictions" curve
        return {"num_gt": npos, "precision": np.zeros(N_RECALL), "confidence": np.zeros(N_RECALL),
                **{k: np.ones(N_RECALL) for k in errors}}

    tp = np.cumsum(is_tp).astype(float)
    fp = np.cumsum(np.logical_not(is_tp)).astype(float)
    rec_points = np.linspace(0.0, 1.0, N_RECALL)
    recall = tp / npos
    out = {"num_gt": npos,
           "precision": np.interp(rec_points, recall, tp / (tp + fp), right=0),
           "confidence": np.interp(rec_points, recall, np.asarray(conf), right=0)}
    mc = np.asarray(match_conf)[::-1]            # ascending, for np.interp
    for key, vals in errors.items():
        out[key] = np.interp(out["confidence"][::-1], mc, _cummean(np.asarray(vals))[::-1])[::-1]
    return out


def calc_ap(md: dict) -> float:
    """AP (fraction) from :func:`accumulate`'s curve, as the nuScenes devkit computes it."""
    prec = md["precision"][round(100 * MIN_RECALL) + 1:] - MIN_PRECISION
    prec[prec < 0] = 0.0
    return float(np.mean(prec)) / (1.0 - MIN_PRECISION)


def calc_tp(md: dict, key: str) -> float:
    """Mean TP error over the recall reached above ``MIN_RECALL`` (1.0 if none is)."""
    first = round(100 * MIN_RECALL) + 1
    nonzero = np.nonzero(md["confidence"])[0]
    last = int(nonzero[-1]) if len(nonzero) else 0
    if last < first:
        return 1.0
    return float(np.mean(md[key][first: last + 1]))


def nuscenes_eval(gt_annos: Sequence[dict], dt_annos: Sequence[dict], classes: Sequence[str]) -> Dict:
    """Per class: AP (%) at each distance threshold and their mean, ATE (m), ASE, AOE (rad) (and
    AVE (m/s), AAE when both sides carry velocities) and the number of ground-truth boxes counted;
    ``summary``: their means over the classes that have ground truth (NaN-skipping, as the devkit),
    and NDS when the motion errors are measured."""
    motion = bool(dt_annos) and all("velocity" in d for d in dt_annos) and all("velocity" in g for g in gt_annos)
    errors = {**TP_ERRORS, **(MOTION_ERRORS if motion else {})}
    per_class = {}
    for cls in classes:
        curves = {th: accumulate(gt_annos, dt_annos, cls, th, motion=motion) for th in DIST_THRESHOLDS}
        if curves[TP_DIST] is None:
            continue
        aps = {f"{th:g}": 100.0 * calc_ap(md) for th, md in curves.items()}
        per_class[cls] = {"AP": aps, "mAP": float(np.mean(list(aps.values()))),
                          **{name: (float("nan") if name in NOT_MEASURED.get(cls, ()) else
                                    calc_tp(curves[TP_DIST], key)) for name, key in errors.items()},
                          "num_gt": curves[TP_DIST]["num_gt"]}
    summary = {"mAP": float(np.mean([v["mAP"] for v in per_class.values()])) if per_class else 0.0}
    for name in errors:
        vals = [v[name] for v in per_class.values() if not np.isnan(v[name])]
        summary[f"m{name}"] = float(np.mean(vals)) if vals else 1.0
    if motion:
        summary["NDS"] = 100.0 * (MEAN_AP_WEIGHT * summary["mAP"] / 100.0
                                  + sum(1.0 - min(1.0, summary[f"m{n}"]) for n in errors)) / (MEAN_AP_WEIGHT + len(errors))
    protocol = ("nuScenes detection metrics (center-distance AP at 0.5/1/2/4 m, TP errors at 2 m), "
                + ("with velocity and attribute errors and NDS" if motion else
                   "KITTI classes, front camera view, no velocity / attributes"))
    return {"classes": per_class, "summary": summary, "protocol": protocol}
