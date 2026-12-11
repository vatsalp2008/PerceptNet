"""FusionStage (plan P4): the second stage at a fixed size, on the end-to-end engine's padded
proposals. It equals the unpadded second stage; padding rows change nothing; on CUDA a graph replay
equals the stage run eagerly, bit for bit, and synchronizes nothing."""

import numpy as np
import pytest
import torch

from perceptnet.data.calibration import Calibration
from perceptnet.models.fusion import ROIFusionHead
from perceptnet.models.fusion_stage import FusionStage, count, engine_proposals, take_detections, take_rows
from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig
from perceptnet.models.perceptnet import PerceptNet, parse_class_policy

SHAPE = (375, 1242)
D, N = 100, 23


def make_calib():
    V2C = np.array([[0, -1, 0, 0], [0, 0, -1, 0], [1, 0, 0, 0]], dtype=float)
    P2 = np.array([[700.0, 0, 600.0, 0], [0, 700.0, 180.0, 0], [0, 0, 1, 0]], dtype=float)
    return Calibration(P2=P2, R0_rect=np.eye(3), Tr_velo_to_cam=V2C)


def make_net(device="cpu", policy=None):
    torch.manual_seed(0)
    net = PerceptNet(PointPillars(PointPillarsConfig(pc_range=(0.0, -8.0, -3.0, 11.2, 8.0, 1.0))).eval(),
                     fusion_head=ROIFusionHead().eval().to(device), class_policy=policy)
    return net


def padded_proposals(seed=0, n=N, device="cpu", garbage=False):
    """The engine's outputs: ``n`` boxes in front of the camera (some leaving the image), zeros after."""
    g = torch.Generator().manual_seed(seed)
    raw = {"boxes": torch.zeros(D, 7), "scores": torch.zeros(D), "labels": torch.zeros(D, dtype=torch.int32),
           "class_probs": torch.zeros(D, 3), "features": torch.zeros(D, 384),
           "n_detections": torch.tensor([n], dtype=torch.int32)}
    rows = slice(0, n) if not garbage else slice(n, D)          # garbage: fill the padding instead
    m = n if not garbage else D - n
    raw["boxes"][rows] = torch.stack([torch.rand(m, generator=g) * 40 + 4, torch.rand(m, generator=g) * 30 - 15,
                                      torch.rand(m, generator=g) - 1.5, torch.rand(m, generator=g) * 3 + 0.5,
                                      torch.rand(m, generator=g) * 2 + 0.5, torch.rand(m, generator=g) + 1.0,
                                      torch.rand(m, generator=g) * 6.28 - 3.14], 1)
    probs = torch.rand(m, 3, generator=g)
    raw["class_probs"][rows], raw["scores"][rows] = probs, probs.max(1).values
    raw["labels"][rows] = probs.argmax(1).to(torch.int32)
    raw["features"][rows] = torch.randn(m, 384, generator=g)
    return {k: v.to(device) for k, v in raw.items()}


def unpadded(net, raw, fmap, calib):
    """The second stage as PerceptNet runs it on the real rows (image_features, refine, decode)."""
    props = engine_proposals(raw)
    feats, valid = net.image_features(None, calib, props["boxes"], SHAPE, camera={"fmap": fmap, "stream": None})
    fused = net.refine(props, feats, valid)
    return {**net.decode_refined(props, fused, camera_used=True), **fused}


def fmap_for(seed=1, device="cpu"):
    return torch.randn(1, 64, 47, 156, generator=torch.Generator().manual_seed(seed)).to(device)


@torch.no_grad()
def test_fixed_stage_equals_the_unpadded_second_stage():
    net, calib, raw, fmap = make_net(), make_calib(), padded_proposals(), fmap_for()
    got = FusionStage(net, cuda_graph=False)(raw, fmap, calib, SHAPE)
    assert count(got) == N and got["boxes"].shape == (D, 7)
    got, ref = take_rows(got, N), unpadded(net, raw, fmap, calib)
    assert torch.equal(got["labels"], ref["labels"])
    for k in ("boxes", "scores", "cls_logits", "box_refine"):
        torch.testing.assert_close(got[k], ref[k], rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_padding_rows_change_nothing():
    net, calib, fmap = make_net(), make_calib(), fmap_for()
    clean = padded_proposals()
    dirty = {k: v.clone() for k, v in clean.items()}
    junk = padded_proposals(seed=5, garbage=True)                 # rows N.. filled, rows ..N zero
    for k in ("boxes", "scores", "labels", "class_probs", "features"):
        dirty[k][N:] = junk[k][N:]
    stage = FusionStage(net, cuda_graph=False)
    a = take_rows(stage(clean, fmap, calib, SHAPE), N)
    b = take_rows(stage(dirty, fmap, calib, SHAPE), N)
    assert all(torch.equal(a[k], b[k]) for k in a)                # each row is computed on its own


@torch.no_grad()
def test_passthrough_class_is_lidar_only_in_the_fixed_stage():
    policy = parse_class_policy({"Cyclist": "passthrough", "Car": {"score": "head", "box": "lidar"}},
                                ["Car", "Pedestrian", "Cyclist"])
    net, calib, raw, fmap = make_net(policy=policy), make_calib(), padded_proposals(), fmap_for()
    got = take_rows(FusionStage(net, cuda_graph=False)(raw, fmap, calib, SHAPE), N)
    props = engine_proposals(raw)
    cyc = props["labels"] == 2
    assert cyc.any() and torch.equal(got["labels"] == 2, cyc)
    assert torch.equal(got["boxes"][cyc], props["boxes"][cyc]) and torch.equal(got["scores"][cyc], props["scores"][cyc])
    car = got["labels"] == 0
    assert torch.equal(got["boxes"][car], props["boxes"][car])     # LiDAR boxes for cars


@torch.no_grad()
def test_no_detections():
    net, calib, fmap = make_net(), make_calib(), fmap_for()
    out = FusionStage(net, cuda_graph=False)(padded_proposals(n=0), fmap, calib, SHAPE)
    assert count(out) == 0 and all(len(v) == 0 for v in take_rows(out, 0).values())


cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


@cuda
@torch.no_grad()
def test_graph_replays_equal_the_eager_stage_bitwise_without_syncs():
    dev = torch.device("cuda")
    policy = parse_class_policy({"Cyclist": "passthrough"}, ["Car", "Pedestrian", "Cyclist"])
    net, calib = make_net(dev, policy), make_calib()
    graphed, eager = FusionStage(net, cuda_graph=True), FusionStage(net, cuda_graph=False)
    for seed in range(4):                                         # the first call captures, the rest replay
        raw, fmap = padded_proposals(seed, n=N + seed, device=dev), fmap_for(seed, dev)
        ref = {k: v.clone() for k, v in eager(raw, fmap, calib, SHAPE).items()}
        if seed:
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
        try:
            got = graphed(raw, fmap, calib, SHAPE)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert all(torch.equal(got[k], ref[k]) for k in ref), seed
    assert graphed.captures == 1
    net.class_policy = None                                       # a new policy is a new graph
    raw, fmap = padded_proposals(device=dev), fmap_for(device=dev)
    assert torch.equal(graphed(raw, fmap, calib, SHAPE)["scores"], eager(raw, fmap, calib, SHAPE)["scores"])
    assert graphed.captures == 2


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_tracker_input_synchronizes_nothing():
    dev = torch.device("cuda")
    classes = ["Car", "Pedestrian", "Cyclist"]
    net, calib = make_net(dev, parse_class_policy({c: "passthrough" for c in classes}, classes)), make_calib()
    net.tracker_input = {1: "plain"}
    stage = FusionStage(net, cuda_graph=True)
    for seed in range(3):
        raw, fmap = padded_proposals(seed, device=dev), fmap_for(seed, dev)
        padded = stage(raw, fmap, calib, SHAPE)
        n = count(padded)                                        # the frame's one synchronization
        out = {**take_rows(padded, n), "proposals": engine_proposals(raw, n), "camera_used": True}
        if seed:                                                  # after the first frame's one-time set-up
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
        try:
            trk = net.tracker_detections(out)
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert len(trk["scores"]) == 2 * n


def tracker_net(device="cpu"):
    classes = ["Car", "Pedestrian", "Cyclist"]
    net = make_net(device, parse_class_policy({c: "passthrough" for c in classes}, classes))
    net.tracker_input = {1: "plain"}
    return net


@torch.no_grad()
def test_the_stage_computes_the_tracker_rows_as_the_frame_would():
    net, calib = tracker_net(), make_calib()
    raw, fmap = padded_proposals(3), fmap_for(3)
    padded = FusionStage(net, cuda_graph=False)(raw, fmap, calib, SHAPE)
    n = count(padded)
    out = {**take_detections(padded, n), "proposals": engine_proposals(raw, n), "camera_used": True}
    staged = net.tracker_detections(out)                          # the stage's rows, handed over
    again = net.tracker_detections({k: v for k, v in out.items() if k != "tracker"})   # decoded afresh
    assert all(torch.equal(staged[k], again[k]) for k in ("boxes", "scores", "labels"))
    assert len(staged["scores"]) == 2 * n
    net.tracker_input = None                                     # no tracker input: no tracker rows
    assert "tracker" not in take_detections(FusionStage(net, cuda_graph=False)(raw, fmap, calib, SHAPE), n)


@cuda
@torch.no_grad()
def test_graph_replays_give_the_tracker_rows_bitwise_without_syncs():
    dev = torch.device("cuda")
    net, calib = tracker_net(dev), make_calib()
    graphed, eager = FusionStage(net, cuda_graph=True), FusionStage(net, cuda_graph=False)
    for seed in range(3):
        raw, fmap = padded_proposals(seed, device=dev), fmap_for(seed, dev)
        ref = eager(raw, fmap, calib, SHAPE)
        n = count(ref)
        ref = take_detections(ref, n)["tracker"]
        if seed:
            torch.cuda.synchronize()
            torch.cuda.set_sync_debug_mode("error")
        try:
            got = take_detections(graphed(raw, fmap, calib, SHAPE), n)["tracker"]
        finally:
            torch.cuda.set_sync_debug_mode("default")
        assert all(torch.equal(got[k], ref[k]) for k in ("boxes", "scores", "labels")), seed
    assert graphed.captures == 1
