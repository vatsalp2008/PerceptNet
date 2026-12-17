"""nuScenes keyframes as training records for the native nuScenes model (ADR-013, step 1).

Reads the v1.0 JSON tables directly (no ``nuscenes-devkit``) and writes one record per keyframe,
in the keyframe's **vehicle frame**: x forward, y left, z up, origin on the ground under the rear
axle (the frame nuScenes' evaluation measures ranges from).

A record holds:

* ``lidar_path`` and up to ``max_sweeps - 1`` earlier ``sweeps`` (20 Hz), each with ``T``, the
  4 x 4 transform from that sweep's LiDAR into the keyframe's vehicle frame (through both ego
  poses), and ``time_lag`` in seconds. The keyframe's own LiDAR transform is ``T_lidar``.
* ``gt_boxes`` ``(N, 7)``: x, y, z (center), l, w, h, yaw; ``gt_velocity`` ``(N, 2)``: vx, vy in
  m/s in the same frame, NaN where the devkit's ``box_velocity`` gives none; ``gt_names``: the
  devkit's 10 detection classes (annotations of other categories are dropped); point counts,
  attributes, visibility and instance tokens; ``bike_racks`` ``(K, 7)``, for the evaluation's
  bicycle-rack filter.
* The scene's name, location and description (night and rain are read from it).

``box_velocity`` follows ``nuscenes.NuScenes.box_velocity``: the difference between the previous
and next annotations of the same object over their time apart (the annotation itself stands in
for a missing neighbour), NaN when they are more than 1.5 s apart (3 s for a centered difference).
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Dict, List, Optional, Sequence

import numpy as np

from perceptnet.data.nuscenes_dataset import make_transform, quaternion_to_matrix

# the devkit's detection classes (nuscenes/eval/detection/config, detection_cvpr_2019), in its order
DETECTION_CLASSES = ("car", "truck", "construction_vehicle", "bus", "trailer", "barrier", "motorcycle", "bicycle",
                     "pedestrian", "traffic_cone")
# nuscenes.eval.detection.utils.category_to_detection_name
CATEGORY_TO_DETECTION = {
    "movable_object.barrier": "barrier",
    "vehicle.bicycle": "bicycle",
    "vehicle.bus.bendy": "bus",
    "vehicle.bus.rigid": "bus",
    "vehicle.car": "car",
    "vehicle.construction": "construction_vehicle",
    "vehicle.motorcycle": "motorcycle",
    "human.pedestrian.adult": "pedestrian",
    "human.pedestrian.child": "pedestrian",
    "human.pedestrian.construction_worker": "pedestrian",
    "human.pedestrian.police_officer": "pedestrian",
    "movable_object.trafficcone": "traffic_cone",
    "vehicle.trailer": "trailer",
    "vehicle.truck": "truck",
}
MAX_TIME_DIFF = 1.5          # s, nuscenes.NuScenes.box_velocity
BIKE_RACK = "static_object.bicycle_rack"     # the devkit's evaluation drops two-wheelers inside one


def read_scene_split(split) -> List[str]:
    """Scene names of a named split (``nuscenes_train``, ``nuscenes_val``, ...) or of a file."""
    from perceptnet.data.kitti_dataset import read_split

    return read_split(split)


class NuScenesTables:
    """The v1.0 tables a record needs, indexed by token."""

    def __init__(self, root, version: str = "v1.0-trainval"):
        self.root, self.version = Path(root), version

        def table(name):
            return json.loads((self.root / version / f"{name}.json").read_text())

        self.sample = {r["token"]: r for r in table("sample")}
        self.sample_data = {r["token"]: r for r in table("sample_data")}
        self.calibrated = {r["token"]: r for r in table("calibrated_sensor")}
        self.ego_pose = {r["token"]: r for r in table("ego_pose")}
        self.annotation = {r["token"]: r for r in table("sample_annotation")}
        sensors = {r["token"]: r["channel"] for r in table("sensor")}
        categories = {r["token"]: r["name"] for r in table("category")}
        self.attribute = {r["token"]: r["name"] for r in table("attribute")}
        self.instance_category = {r["token"]: categories[r["category_token"]] for r in table("instance")}
        self.scene = {r["name"]: r for r in table("scene")}
        self.scene_by_token = {r["token"]: r for r in self.scene.values()}
        logs_path = self.root / version / "log.json"
        self.location = ({r["token"]: r.get("location", "") for r in table("log")} if logs_path.is_file() else {})
        self.lidar_key: Dict[str, dict] = {}             # sample token -> its LIDAR_TOP keyframe sample_data
        for sd in self.sample_data.values():
            if sd["is_key_frame"] and sensors[self.calibrated[sd["calibrated_sensor_token"]]["sensor_token"]] \
                    == "LIDAR_TOP":
                self.lidar_key[sd["sample_token"]] = sd
        self.annotations_of: Dict[str, List[dict]] = {}
        for a in self.annotation.values():
            self.annotations_of.setdefault(a["sample_token"], []).append(a)

    def pose(self, sd: dict) -> np.ndarray:
        """4 x 4 transform from a sample_data's sensor to the global frame."""
        ego = self.ego_pose[sd["ego_pose_token"]]
        cs = self.calibrated[sd["calibrated_sensor_token"]]
        return make_transform(ego["rotation"], ego["translation"]) @ make_transform(cs["rotation"], cs["translation"])

    def box_velocity(self, ann: dict, max_time_diff: float = MAX_TIME_DIFF) -> np.ndarray:
        """Global-frame velocity ``(3,)`` of an annotation (``nuscenes.NuScenes.box_velocity``)."""
        has_prev, has_next = bool(ann["prev"]), bool(ann["next"])
        if not has_prev and not has_next:
            return np.full(3, np.nan)
        first = self.annotation[ann["prev"]] if has_prev else ann
        last = self.annotation[ann["next"]] if has_next else ann
        diff = np.asarray(last["translation"], dtype=np.float64) - np.asarray(first["translation"], dtype=np.float64)
        dt = 1e-6 * (self.sample[last["sample_token"]]["timestamp"] - self.sample[first["sample_token"]]["timestamp"])
        if has_prev and has_next:
            max_time_diff *= 2                           # a centered difference may span twice as long
        if dt > max_time_diff or dt <= 0:
            return np.full(3, np.nan)
        return diff / dt


def keyframe_tokens(tables: NuScenesTables, scenes: Sequence[str]) -> List[str]:
    """Keyframe (sample) tokens of the given scenes, scene by scene in driving order."""
    tokens = []
    for name in scenes:
        if name not in tables.scene:
            raise KeyError(f"scene {name!r} is not in {tables.version}")
        token = tables.scene[name]["first_sample_token"]
        while token:
            tokens.append(token)
            token = tables.sample[token]["next"]
    return tokens


def make_record(tables: NuScenesTables, token: str, max_sweeps: int = 10) -> dict:
    """The training record of one keyframe (see the module docstring)."""
    sample = tables.sample[token]
    key = tables.lidar_key[token]
    ego = tables.ego_pose[key["ego_pose_token"]]
    T_global_ego = make_transform(ego["rotation"], ego["translation"])
    T_ego_global = np.linalg.inv(T_global_ego)
    cs = tables.calibrated[key["calibrated_sensor_token"]]
    t_key = key["timestamp"]

    sweeps = []
    sd = key
    while len(sweeps) < max_sweeps - 1 and sd["prev"]:
        sd = tables.sample_data[sd["prev"]]
        sweeps.append({"path": sd["filename"], "T": (T_ego_global @ tables.pose(sd)).astype(np.float32),
                       "time_lag": float(1e-6 * (t_key - sd["timestamp"]))})

    boxes, velocity, names, n_lidar, n_radar, attrs, visibility, instances = [], [], [], [], [], [], [], []
    racks = []
    R_ego_global = T_ego_global[:3, :3]

    def to_frame(a):
        center = T_ego_global @ np.r_[np.asarray(a["translation"], dtype=np.float64), 1.0]
        R = R_ego_global @ quaternion_to_matrix(a["rotation"])
        width, length, height = a["size"]
        return [center[0], center[1], center[2], length, width, height, np.arctan2(R[1, 0], R[0, 0])]

    for a in tables.annotations_of.get(token, []):
        category = tables.instance_category[a["instance_token"]]
        if category == BIKE_RACK:
            racks.append(to_frame(a))
        name = CATEGORY_TO_DETECTION.get(category)
        if name is None:
            continue
        boxes.append(to_frame(a))
        velocity.append((R_ego_global @ tables.box_velocity(a))[:2])
        names.append(name)
        n_lidar.append(int(a["num_lidar_pts"]))
        n_radar.append(int(a.get("num_radar_pts", 0)))
        attrs.append(",".join(tables.attribute[t] for t in a["attribute_tokens"]))
        visibility.append(int(a["visibility_token"]) if str(a.get("visibility_token", "")).isdigit() else 0)
        instances.append(a["instance_token"])

    scene = tables.scene_by_token[sample["scene_token"]]
    return {
        "token": token,
        "scene": scene["name"],
        "location": tables.location.get(scene.get("log_token", ""), ""),
        "description": scene.get("description", ""),
        "timestamp": int(sample["timestamp"]),
        "lidar_path": key["filename"],
        "T_lidar": make_transform(cs["rotation"], cs["translation"]).astype(np.float32),
        "sweeps": sweeps,
        "gt_boxes": np.asarray(boxes, dtype=np.float32).reshape(-1, 7),
        "gt_velocity": np.asarray(velocity, dtype=np.float32).reshape(-1, 2),
        "gt_names": np.asarray(names, dtype=object),
        "num_lidar_pts": np.asarray(n_lidar, dtype=np.int64),
        "num_radar_pts": np.asarray(n_radar, dtype=np.int64),
        "attributes": np.asarray(attrs, dtype=object),
        "visibility": np.asarray(visibility, dtype=np.int64),
        "instance_tokens": np.asarray(instances, dtype=object),
        "bike_racks": np.asarray(racks, dtype=np.float32).reshape(-1, 7),
        # the vehicle frame's orientation in the world (tilted on slopes): the devkit measures ranges and
        # center distances on the world's ground plane, so the metric rotates by it (nuscenes_metrics)
        "ego_rotation": quaternion_to_matrix(ego["rotation"]).astype(np.float32),
    }


def build_records(root, version: str, scenes: Sequence[str], max_sweeps: int = 10,
                  tables: Optional[NuScenesTables] = None, log_every: int = 0) -> List[dict]:
    """Records of every keyframe of ``scenes``."""
    tables = tables or NuScenesTables(root, version)
    records = []
    for i, token in enumerate(keyframe_tokens(tables, scenes)):
        records.append(make_record(tables, token, max_sweeps))
        if log_every and (i + 1) % log_every == 0:
            print(f"  {i + 1} keyframes", flush=True)
    return records


def summarize(records: Sequence[dict]) -> dict:
    """Counts for a log line and the provenance file: keyframes, scenes, objects per class."""
    counts = Counter(n for r in records for n in r["gt_names"])
    return {"keyframes": len(records), "scenes": len({r["scene"] for r in records}),
            "objects": {c: int(counts.get(c, 0)) for c in DETECTION_CLASSES},
            "with_velocity": int(sum(np.isfinite(r["gt_velocity"]).all(1).sum() for r in records)),
            "mean_sweeps": float(np.mean([len(r["sweeps"]) for r in records])) if records else 0.0}
