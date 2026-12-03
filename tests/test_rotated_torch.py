"""Batched torch rotated-BEV IoU agrees with the exact NumPy clipper."""

import numpy as np
import torch

from perceptnet.geometry.iou import iou_bev
from perceptnet.geometry.rotated_torch import pairwise_bev_iou


def random_boxes(n, seed=0, spread=6.0):
    rng = np.random.default_rng(seed)
    b = np.zeros((n, 7))
    b[:, :2] = rng.uniform(-spread, spread, (n, 2))
    b[:, 3:5] = rng.uniform(0.4, 5.0, (n, 2))
    b[:, 5] = 1.5
    b[:, 6] = rng.uniform(-np.pi, np.pi, n)
    return b


def test_matches_numpy_reference():
    b = random_boxes(120)
    ref = iou_bev(b, b)
    np.fill_diagonal(ref, 0.0)
    got = pairwise_bev_iou(torch.as_tensor(b, dtype=torch.float64)).numpy()
    assert np.abs(got - ref).max() < 1e-9
    assert (ref > 0).sum() > 200                      # the test actually exercises overlaps


def test_special_cases():
    car = np.array([10.0, 0.0, -1.0, 4.0, 1.6, 1.5, 0.3])
    same = np.stack([car, car])
    assert abs(pairwise_bev_iou(torch.as_tensor(same))[0, 1].item() - 1.0) < 1e-6   # identical
    rot = car.copy()
    rot[6] += np.pi                                                                    # same footprint
    assert abs(pairwise_bev_iou(torch.as_tensor(np.stack([car, rot])))[0, 1].item() - 1.0) < 1e-6
    far = car.copy()
    far[0] += 50
    assert pairwise_bev_iou(torch.as_tensor(np.stack([car, far])))[0, 1].item() == 0.0
    inside = car.copy()
    inside[3:5] = [1.0, 0.5]                                                           # contained
    expect = (1.0 * 0.5) / (4.0 * 1.6)
    assert abs(pairwise_bev_iou(torch.as_tensor(np.stack([car, inside])))[0, 1].item() - expect) < 1e-6
    assert pairwise_bev_iou(torch.zeros(0, 7)).shape == (0, 0)


def test_iou_3d_cross_matches_numpy():
    from perceptnet.geometry.iou import iou_3d
    from perceptnet.geometry.rotated_torch import iou_3d_cross

    a, b = random_boxes(60, seed=1), random_boxes(25, seed=2)
    a[:, 2] = np.random.default_rng(3).uniform(-1.5, 0.5, 60)
    a[:, 5] = np.random.default_rng(4).uniform(0.5, 2.0, 60)
    ref = iou_3d(a, b)
    got = iou_3d_cross(torch.as_tensor(a), torch.as_tensor(b)).numpy()
    assert np.abs(got - ref).max() < 1e-9 and (ref > 0).sum() > 20
    assert iou_3d_cross(torch.zeros(0, 7), torch.as_tensor(b)).shape == (0, 25)
