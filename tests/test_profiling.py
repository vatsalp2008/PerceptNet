"""perceptnet.profiling: stage clocks are free when off and add up when on."""

import time

import pytest
import torch

from perceptnet import profiling
from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig
from perceptnet.models.perceptnet import PerceptNet


@pytest.fixture
def profiling_on():
    profiling.enable(True)
    yield
    profiling.enable(False)


def small_net():
    torch.manual_seed(0)
    cfg = PointPillarsConfig(pc_range=(0.0, -12.8, -3.0, 25.6, 12.8, 1.0), backbone_layer_nums=(1, 1, 1),
                             max_points_per_pillar=8, max_pillars=500)
    return PerceptNet(PointPillars(cfg).eval(), score_threshold=0.0, max_detections=20)


def cloud(n=600):
    g = torch.Generator().manual_seed(0)
    return torch.cat([torch.rand(n, 1, generator=g) * 25, torch.rand(n, 1, generator=g) * 25 - 12.5,
                      torch.rand(n, 1, generator=g) * 2 - 2, torch.rand(n, 1, generator=g)], 1)


def test_off_by_default_and_free():
    assert not profiling.enabled()
    with profiling.frame() as rec:
        assert rec is None
        assert profiling.stage("x") is profiling.stage("y")             # one shared no-op object


def test_nested_stages_cover_the_lidar_pipeline(profiling_on):
    net, pts = small_net(), cloud()
    with torch.no_grad(), profiling.frame(cuda=False) as rec:
        with profiling.stage("total"):
            net.predict(pts, modality="lidar_only")
    host = rec.host_ms()
    for name in ("pillarize", "pfn", "scatter", "dense", "decode", "nms", "gather"):
        assert f"total/propose/{name}" in host, name
    inner = sum(v for k, v in host.items() if k.count("/") == 2)
    assert inner <= host["total/propose"] <= host["total"]             # children fit in their parent
    assert inner >= 0.5 * host["total/propose"]                        # ... and account for most of it
    assert rec.gpu_ms() == {}                                          # no CUDA events without a GPU


def test_frames_are_per_thread_and_restored(profiling_on):
    with profiling.frame(cuda=False) as outer:
        with profiling.frame(cuda=False) as inner:
            with profiling.stage("a"):
                pass
        with profiling.stage("b"):
            time.sleep(0.001)
    assert list(inner.host_ms()) == ["a"] and list(outer.host_ms()) == ["b"]
    assert outer.host_ms()["b"] >= 1.0


def test_summary_and_cpu_sync_count():
    s = profiling.summarize([{"a": 1.0, "b": 2.0}, {"a": 3.0}])
    assert s["a"]["p50"] == 2.0 and s["a"]["frames"] == 2 and s["b"]["frames"] == 1
    with profiling.count_syncs() as syncs:
        torch.ones(3).sum().item()
    assert syncs["n"] == 0                                             # CPU: nothing to synchronize


def test_environment_names_no_user_or_host():
    env = profiling.environment()
    assert env["torch"] == torch.__version__ and "host" not in env and "user" not in env


@pytest.mark.gpu
def test_gpu_events_and_sync_count(profiling_on):
    net = small_net()
    net.lidar.cuda()
    pts = cloud().cuda()
    with torch.no_grad(), profiling.frame() as rec, profiling.count_syncs() as syncs:
        net.predict(pts, modality="lidar_only")
    torch.cuda.synchronize()
    assert rec.gpu_ms()["propose/dense"] > 0
    assert syncs["n"] > 0                                              # e.g. nonzero() in decode
