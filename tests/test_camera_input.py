"""The camera's input conversion (plan P4): decoded bytes converted on the device give the network
exactly the input the float path gives, so the ROS node can upload a quarter of the bytes."""

import numpy as np
import pytest
import torch

from perceptnet.models.camera_branch import PAD_VALUE, image_hw, is_hwc_uint8, network_input
from perceptnet.ros2.conversions import rgb_to_tensor


def random_rgb(h=375, w=1242, seed=0):
    return np.random.default_rng(seed).integers(0, 256, (h, w, 3), dtype=np.uint8)


@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_bytes_and_floats_give_the_same_network_input(dtype):
    rgb = random_rgb()
    rgb[0, :3] = [[0, 0, 0], [255, 255, 255], [114, 128, 1]]          # the extremes and the pad gray
    from_bytes = network_input(torch.from_numpy(rgb), dtype, "cpu")
    from_floats = network_input(rgb_to_tensor(rgb), dtype, "cpu")
    assert from_bytes.shape == from_floats.shape == (1, 3, 384, 1248)
    assert from_bytes.dtype == from_floats.dtype == dtype
    assert torch.equal(from_bytes, from_floats)
    assert from_bytes.is_contiguous()
    pad = torch.tensor(PAD_VALUE, dtype=torch.float32).to(dtype)
    assert torch.all(from_bytes[..., 375:, :] == pad) and torch.all(from_bytes[..., :, 1242:] == pad)


def test_image_sizes_in_both_layouts():
    rgb = random_rgb(370, 1224)
    assert image_hw(torch.from_numpy(rgb)) == (370, 1224) == image_hw(rgb_to_tensor(rgb))
    assert image_hw(rgb_to_tensor(rgb)[None]) == (370, 1224)
    assert is_hwc_uint8(torch.from_numpy(rgb)) and not is_hwc_uint8(rgb_to_tensor(rgb))
    assert not is_hwc_uint8(torch.zeros(3, 4, 4, dtype=torch.uint8))     # a byte image must be (H, W, 3)


def test_camera_only_sees_the_same_image_in_both_layouts():
    from perceptnet.models.lidar_branch import PointPillars
    from perceptnet.models.perceptnet import PerceptNet

    seen = []

    class StubCamera:
        class yolo:
            names = {0: "car"}

        def detect(self, bgr, conf):
            seen.append(bgr)
            return {"boxes": np.zeros((0, 4)), "scores": np.zeros(0), "labels": np.zeros(0, dtype=int)}

    from perceptnet.data.calibration import Calibration

    V2C = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], dtype=float)
    P2 = np.array([[700.0, 0, 48.0, 0], [0, 700.0, 32.0, 0], [0, 0, 1, 0]], dtype=float)
    calib = Calibration(P2=P2, R0_rect=np.eye(3), Tr_velo_to_cam=V2C)
    net = PerceptNet(PointPillars().eval(), camera_branch=StubCamera())
    rgb = random_rgb(64, 96)
    net.camera_only(torch.from_numpy(rgb), calib)
    net.camera_only(rgb_to_tensor(rgb), calib)
    assert len(seen) == 2 and np.array_equal(seen[0], seen[1]) and np.array_equal(seen[0], rgb[..., ::-1])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("dtype", [torch.float32, torch.float16])
def test_pinned_bytes_on_cuda_give_the_float_path_input(dtype):
    rgb = random_rgb(seed=3)
    pinned = torch.from_numpy(rgb).pin_memory()
    from_bytes = network_input(pinned, dtype, "cuda")
    torch.cuda.synchronize()
    from_floats = network_input(rgb_to_tensor(rgb), dtype, "cuda")
    assert from_bytes.is_cuda and torch.equal(from_bytes, from_floats)
