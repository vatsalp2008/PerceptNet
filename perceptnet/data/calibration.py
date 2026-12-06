"""KITTI sensor calibration and coordinate-frame projection.

The projection chain (LiDAR point -> image pixel) is:

    x_img_homog = P2 @ R0_rect(4x4) @ Tr_velo_to_cam(4x4) @ [x, y, z, 1]^T
    (u, v) = x_img_homog[:2] / x_img_homog[2]

Shape conventions that cause the classic 3D bugs (handled here once):

  - ``P2``            is 3x4 (intrinsics + baseline of the left color camera).
  - ``R0_rect``       is 3x3, lifted to 4x4 with a 1 in the bottom-right corner.
  - ``Tr_velo_to_cam`` is 3x4, lifted to 4x4 with [0,0,0,1] as the last row.
  - Points behind the image plane (depth <= 0) must be filtered *before* the
    perspective divide or you get NaNs / wraparound pixels.
  - KITTI ``label_2`` boxes are in the rectified *camera* frame, not the LiDAR
    frame -- use :func:`boxes_camera_to_lidar` to bring them into the LiDAR frame
    used by the detector.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from perceptnet.geometry.heading import rotation_y_to_lidar_yaw


def cart_to_hom(points: np.ndarray) -> np.ndarray:
    """``(N, 3)`` -> ``(N, 4)`` by appending a column of ones."""
    points = np.asarray(points, dtype=np.float64)
    return np.concatenate([points, np.ones((points.shape[0], 1))], axis=1)


class Calibration:
    """Holds KITTI calibration matrices and the projections between frames."""

    def __init__(self, P2, R0_rect, Tr_velo_to_cam):
        self.P2 = np.asarray(P2, dtype=np.float64).reshape(3, 4)
        self.R0 = np.asarray(R0_rect, dtype=np.float64).reshape(3, 3)
        self.V2C = np.asarray(Tr_velo_to_cam, dtype=np.float64).reshape(3, 4)

        self.R0_4x4 = np.eye(4)
        self.R0_4x4[:3, :3] = self.R0

        self.V2C_4x4 = np.eye(4)
        self.V2C_4x4[:3, :4] = self.V2C

        # Cached inverses for camera -> LiDAR (used for label boxes).
        self._R0_inv = np.linalg.inv(self.R0_4x4)
        self._V2C_inv = np.linalg.inv(self.V2C_4x4)
        self._device_matrices = {}

    def device_matrices(self, device):
        """``(R0 @ V2C, P2)`` as float64 torch tensors on ``device``, copied there once per device:
        the matrices of :meth:`velo_to_rect` (multiplied in numpy's order) and :meth:`rect_to_image`."""
        import torch

        key = str(device)
        if key not in self._device_matrices:
            self._device_matrices[key] = (
                torch.as_tensor(self.R0_4x4 @ self.V2C_4x4, dtype=torch.float64, device=device),
                torch.as_tensor(self.P2, dtype=torch.float64, device=device))
        return self._device_matrices[key]

    # ------------------------------------------------------------------ #
    # Parsing
    # ------------------------------------------------------------------ #
    @classmethod
    def from_file(cls, path) -> "Calibration":
        """Parse a KITTI calibration file: the object benchmark's ``calib/xxxxxx.txt``
        (``R0_rect:``, ``Tr_velo_to_cam:``) or the tracking benchmark's ``calib/<seq>.txt``
        (``R_rect``, ``Tr_velo_cam``, colons optional)."""
        values = {}
        for line in Path(path).read_text().splitlines():
            parts = line.replace(":", " ").split()
            if len(parts) > 1:
                try:
                    values[parts[0]] = np.array([float(v) for v in parts[1:]])
                except ValueError:
                    continue
        return cls(
            P2=values["P2"],
            R0_rect=values["R0_rect"] if "R0_rect" in values else values["R_rect"],
            Tr_velo_to_cam=values["Tr_velo_to_cam"] if "Tr_velo_to_cam" in values else values["Tr_velo_cam"],
        )

    # ------------------------------------------------------------------ #
    # LiDAR <-> camera (rectified) <-> image
    # ------------------------------------------------------------------ #
    def velo_to_rect(self, points: np.ndarray) -> np.ndarray:
        """LiDAR ``(N, 3)`` -> rectified-camera ``(N, 3)``."""
        pts_h = cart_to_hom(points)
        rect = (self.R0_4x4 @ self.V2C_4x4 @ pts_h.T).T
        return rect[:, :3]

    def rect_to_velo(self, points_rect: np.ndarray) -> np.ndarray:
        """Rectified-camera ``(N, 3)`` -> LiDAR ``(N, 3)``."""
        pts_h = cart_to_hom(points_rect)
        velo = (self._V2C_inv @ self._R0_inv @ pts_h.T).T
        return velo[:, :3]

    def rect_to_image(self, points_rect: np.ndarray):
        """Rectified-camera ``(N, 3)`` -> (pixels ``(N, 2)``, depth ``(N,)``)."""
        pts_h = cart_to_hom(points_rect)
        img = (self.P2 @ pts_h.T).T            # (N, 3)
        depth = img[:, 2]
        # Guard the perspective divide; pixels for depth<=0 are meaningless and
        # are reported via the depth value (callers should mask on depth > 0).
        safe = np.where(np.abs(depth) < 1e-6, 1e-6, depth)
        uv = img[:, :2] / safe[:, None]
        return uv, depth

    def velo_to_image(self, points: np.ndarray):
        """LiDAR ``(N, 3)`` -> (pixels ``(N, 2)``, depth ``(N,)``)."""
        return self.rect_to_image(self.velo_to_rect(points))

    def project_lidar_to_image(
        self, points: np.ndarray, image_shape=None
    ):
        """Project LiDAR points to the image and return only the visible ones.

        Args:
            points: ``(N, 3)`` or ``(N, 4)`` (extra columns, e.g. intensity, ignored).
            image_shape: optional ``(height, width)`` to clip to the image bounds.

        Returns:
            ``(uv, depth, mask)`` where ``mask`` is the boolean index into the input
            of points that are in front of the camera (and inside the image, if
            ``image_shape`` is given). ``uv`` and ``depth`` are already masked.
        """
        points = np.asarray(points, dtype=np.float64)
        uv, depth = self.velo_to_image(points[:, :3])
        mask = depth > 1e-3                                  # in front of camera
        if image_shape is not None:
            h, w = image_shape[:2]
            mask &= (
                (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
            )
        return uv[mask], depth[mask], mask


def fov_mask_torch(calib: "Calibration", points, image_shape):
    """:meth:`Calibration.project_lidar_to_image`'s mask, computed with torch where ``points``
    are (the GPU for the ROS node, plan P2): the same float64 steps (LiDAR -> rectified camera ->
    image, depth > 1e-3, inside ``(height, width)``). GPU and CPU matrix products may round the
    last bit differently, so a point exactly on the image border can differ; measured, see
    ``scripts/benchmark.py --node --cpu-fov-crop``."""
    import torch

    pts = torch.as_tensor(points)
    dev = pts.device
    m1, p2 = calib.device_matrices(dev)                  # R0 @ V2C, as numpy's chain multiplies them
    ones = torch.ones((len(pts), 1), dtype=torch.float64, device=dev)
    rect = (m1 @ torch.cat([pts[:, :3].double(), ones], 1).T).T[:, :3]
    img = (p2 @ torch.cat([rect, ones], 1).T).T
    depth = img[:, 2]
    safe = torch.where(depth.abs() < 1e-6, torch.full_like(depth, 1e-6), depth)
    u, v = img[:, 0] / safe, img[:, 1] / safe
    h, w = image_shape[:2]
    return (depth > 1e-3) & (u >= 0) & (u < w) & (v >= 0) & (v < h)


def boxes_camera_to_lidar(boxes_cam: np.ndarray, calib: Calibration) -> np.ndarray:
    """Convert KITTI camera-frame boxes to the canonical LiDAR box format.

    Args:
        boxes_cam: ``(N, 7)`` ``[x, y, z, l, w, h, rotation_y]`` where ``(x, y, z)`` is
            the *bottom-center* in rectified-camera coords (the KITTI label layout).
        calib: calibration for this frame.

    Returns:
        ``(N, 7)`` ``[x, y, z, dx, dy, dz, heading]`` in the LiDAR frame, with the
        center at the box centroid (z raised by h/2).
    """
    boxes_cam = np.atleast_2d(np.asarray(boxes_cam, dtype=np.float64))
    xyz_cam = boxes_cam[:, :3]
    l, w, h = boxes_cam[:, 3], boxes_cam[:, 4], boxes_cam[:, 5]
    ry = boxes_cam[:, 6]

    xyz_lidar = calib.rect_to_velo(xyz_cam)
    xyz_lidar[:, 2] += h / 2.0                       # bottom-center -> centroid
    yaw = rotation_y_to_lidar_yaw(ry)
    return np.column_stack([xyz_lidar, l, w, h, yaw])


def boxes_lidar_to_camera(boxes_lidar: np.ndarray, calib: Calibration) -> np.ndarray:
    """Inverse of :func:`boxes_camera_to_lidar`.

    Returns ``(N, 7)`` ``[x, y, z, l, w, h, rotation_y]`` with ``(x, y, z)`` the
    bottom-center in rectified-camera coordinates — the KITTI ``label_2`` layout, so
    predictions can be written out for the official devkit.
    """
    from perceptnet.geometry.heading import lidar_yaw_to_rotation_y

    boxes_lidar = np.atleast_2d(np.asarray(boxes_lidar, dtype=np.float64))
    if len(boxes_lidar) == 0:
        return np.zeros((0, 7))
    bottom = boxes_lidar[:, :3].copy()
    bottom[:, 2] -= boxes_lidar[:, 5] / 2.0          # centroid -> bottom-center
    xyz_cam = calib.velo_to_rect(bottom)
    ry = lidar_yaw_to_rotation_y(boxes_lidar[:, 6])
    return np.column_stack([xyz_cam, boxes_lidar[:, 3], boxes_lidar[:, 4], boxes_lidar[:, 5], ry])
