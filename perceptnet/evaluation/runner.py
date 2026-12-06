"""Run a model over a KITTI split and score it with the official protocol.

Shared by ``scripts/evaluate.py``, the periodic validation inside the training
scripts, and the robustness study, so every reported number goes through the same
path: predict -> keep boxes that project into the image -> KITTI annotation dicts
-> :func:`perceptnet.evaluation.kitti_eval.kitti_eval`.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np
import torch

from perceptnet.data.calibration import Calibration, boxes_lidar_to_camera
from perceptnet.evaluation.kitti_eval import kitti_eval
from perceptnet.models.fusion import boxes_lidar_to_image_rois


def detections_to_anno(boxes, scores, labels, calib: Calibration, image_shape,
                       classes: Sequence[str]) -> dict:
    """Detections (LiDAR frame) -> KITTI evaluator dict, dropping boxes outside the image.

    The 2D ``bbox`` is the projected 3D box clipped to the image; the evaluator uses
    its height for the difficulty filter, exactly as the KITTI devkit does.
    ``boxes_camera`` are the same boxes in KITTI's camera-frame label format (what the
    result files hold and what the evaluator intersects).
    """
    boxes = np.asarray(torch.as_tensor(boxes).detach().cpu(), dtype=np.float64).reshape(-1, 7)
    scores = np.asarray(torch.as_tensor(scores).detach().cpu(), dtype=np.float64).reshape(-1)
    labels = np.asarray(torch.as_tensor(labels).detach().cpu(), dtype=np.int64).reshape(-1)
    rois, valid = boxes_lidar_to_image_rois(boxes, calib, image_shape)
    boxes, scores, labels, rois = boxes[valid], scores[valid], labels[valid], rois[valid]
    return {
        "name": np.array([classes[i] for i in labels], dtype=object),
        "bbox": rois.reshape(-1, 4),
        "score": scores,
        "boxes_lidar": boxes,
        "boxes_camera": boxes_lidar_to_camera(boxes, calib).reshape(-1, 7),
    }


def write_kitti_label_file(path, anno: dict, calib: Calibration) -> None:
    """Write one frame's detections in KITTI ``label_2`` result format.

    Columns: type, truncation (-1), occlusion (-1), alpha, bbox x1 y1 x2 y2,
    h w l, x y z (camera, bottom-center), rotation_y, score — ready for the official
    C++ devkit (``evaluate_object``) as an independent check of our numbers.
    """
    lines = []
    boxes_cam = anno["boxes_camera"] if "boxes_camera" in anno else boxes_lidar_to_camera(anno["boxes_lidar"], calib)
    for i in range(len(anno["name"])):
        bl = anno["boxes_lidar"][i]
        x, y, z, l, w, h, ry = boxes_cam[i]
        alpha = -np.arctan2(-bl[1], bl[0]) + ry
        x1, y1, x2, y2 = anno["bbox"][i]
        lines.append(
            f"{anno['name'][i]} -1 -1 {alpha:.4f} {x1:.2f} {y1:.2f} {x2:.2f} {y2:.2f} "
            f"{h:.4f} {w:.4f} {l:.4f} {x:.4f} {y:.4f} {z:.4f} {ry:.4f} {anno['score'][i]:.6f}"
        )
    Path(path).write_text("\n".join(lines) + ("\n" if lines else ""))


class _FramesWithAnnotations(torch.utils.data.Dataset):
    """``(sample, ground-truth annotation)`` per frame, so DataLoader workers can do the
    file reading (cloud, image, calibration, labels) while the GPU predicts."""

    def __init__(self, dataset, indices: Sequence[int]):
        self.dataset, self.indices = dataset, list(indices)

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, k: int):
        sample = self.dataset[self.indices[k]]
        return sample, self.dataset.get_annotation(sample["frame_id"])


def _as_is(item):
    return item


def predict_dataset(
    predict_fn: Callable[[dict], dict],
    dataset,
    classes: Sequence[str],
    indices: Optional[Sequence[int]] = None,
    frame_transform: Optional[Callable[[dict], dict]] = None,
    save_dir=None,
    log_every: int = 500,
    num_workers: int = 0,
) -> Tuple[List[dict], List[dict], dict]:
    """Predict every frame and collect ``(gt_annos, dt_annos, timing)``.

    Args:
        predict_fn: ``sample -> {boxes, scores, labels}`` (LiDAR-frame boxes).
        dataset: a :class:`KITTIDataset` (uses ``__getitem__`` and ``get_annotation``).
        frame_transform: optional perturbation applied to each sample first
            (robustness scenarios; seeded per frame, so worker order does not matter).
        save_dir: if set, KITTI-format result files are written there.
        num_workers: DataLoader workers that load frames ahead of the model (0: load
            in this process). Results are identical either way; on a network
            filesystem the file reads, not the network, set the pace.
    """
    indices = list(range(len(dataset))) if indices is None else list(indices)
    if save_dir is not None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
    frames = _FramesWithAnnotations(dataset, indices)
    if num_workers > 0:
        frame_iter = torch.utils.data.DataLoader(frames, batch_size=None, shuffle=False, num_workers=num_workers,
                                                 collate_fn=_as_is, prefetch_factor=4)
    else:
        frame_iter = (frames[k] for k in range(len(frames)))
    gt_annos, dt_annos, times = [], [], []
    for n, (sample, gt) in enumerate(frame_iter):
        if frame_transform is not None:
            sample = frame_transform(sample)
        t0 = time.perf_counter()
        out = predict_fn(sample)
        times.append(time.perf_counter() - t0)
        dt = detections_to_anno(out["boxes"], out["scores"], out["labels"], sample["calib"],
                                sample["image_shape"], classes)
        dt_annos.append(dt)
        gt_annos.append(gt)
        if save_dir is not None:
            write_kitti_label_file(Path(save_dir) / f"{sample['frame_id']}.txt", dt, sample["calib"])
        if log_every and (n + 1) % log_every == 0:
            print(f"  predicted {n + 1}/{len(indices)} frames")
    timing = {"frames": len(times), "mean_ms": 1000 * float(np.mean(times)) if times else 0.0}
    return gt_annos, dt_annos, timing


def evaluate_model(predict_fn, dataset, classes, metrics=("bev", "3d"), min_overlaps=None,
                   interpolation: str = "official", annos_out: Optional[dict] = None, **kwargs) -> Tuple[dict, dict]:
    """Predict + KITTI-evaluate; returns ``(results, timing)``. ``annos_out``: a dict that receives
    the per-frame ``gt`` and ``dt`` annotations (for the bootstrap, perceptnet/evaluation/bootstrap.py)."""
    gt, dt, timing = predict_dataset(predict_fn, dataset, classes, **kwargs)
    if annos_out is not None:
        annos_out.update({"gt": gt, "dt": dt})
    return kitti_eval(gt, dt, classes=classes, metrics=metrics, min_overlaps=min_overlaps,
                      interpolation=interpolation), timing


def moderate_map(results: dict, metric: str = "3d", recall: str = "R40") -> float:
    """Mean over classes of the Moderate AP (the headline KITTI number)."""
    per_cls = results[metric]
    return float(np.mean([v["moderate"][recall] for v in per_cls.values()]))
