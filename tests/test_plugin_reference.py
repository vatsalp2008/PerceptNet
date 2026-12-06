"""perceptnet.optimization.plugin_reference: the plugins' specification equals the reference model."""

import pytest
import torch

from perceptnet.models.lidar_branch import PointPillars, PointPillarsConfig, points_to_pillars
from perceptnet.models.postprocess import decode_detections
from perceptnet.models.perceptnet import gather_bev_features
from perceptnet.optimization import plugin_reference as ref


def cfg(max_pillars=500, max_points=8):
    return PointPillarsConfig(pc_range=(0.0, -6.4, -3.0, 12.8, 6.4, 1.0), voxel_size=(0.16, 0.16, 4.0),
                              max_points_per_pillar=max_points, max_pillars=max_pillars, backbone_layer_nums=(1, 1, 1))


def cloud(n=3000, seed=0):
    g = torch.Generator().manual_seed(seed)
    # clustered points (so pillars fill past the cap), some out of range
    centers = torch.rand(40, 2, generator=g) * torch.tensor([12.8, 12.8]) - torch.tensor([0.0, 6.4])
    pick = torch.randint(0, 40, (n,), generator=g)
    xy = centers[pick] + torch.randn(n, 2, generator=g) * 0.12
    z = torch.rand(n, 1, generator=g) * 4.5 - 3.2
    return torch.cat([xy, z, torch.rand(n, 1, generator=g)], 1)


@pytest.mark.parametrize("max_pillars", [500, 60])          # uncapped, and capped with ties
def test_pillarize_matches_the_reference_pillars(max_pillars):
    c = cfg(max_pillars=max_pillars)
    pts = cloud()
    padded = torch.cat([pts, torch.full((500, 4), 7.0)])     # capacity beyond the real points
    got = ref.pillarize(padded, len(pts), c)
    vox, coords, num = points_to_pillars(pts, c)
    nx = c.grid_size[0]
    want = {int(iy) * nx + int(ix): (int(k), v[:int(k)]) for (iy, ix), k, v in zip(coords, num, vox)}
    m = got["n_pillars"]
    assert m == len(want) and (got["slot"][len(pts):] == -1).all()
    for s in range(m):
        cell = int(got["coords"][s, 0]) * nx + int(got["coords"][s, 1])
        k, points = want[cell]
        assert int(got["count"][s]) == k
        assert torch.equal(padded[got["slot"] == s], points)               # same points, same order
    assert (got["coords"][m:] == -1).all() and (got["count"][m:] == 0).all()


@pytest.mark.parametrize("mask_after_relu", [False, True])
def test_folded_pfn_scatter_matches_the_pseudo_image(mask_after_relu):
    torch.manual_seed(0)
    c = cfg(max_pillars=60)
    c.pfn_mask_after_relu = mask_after_relu
    model = PointPillars(c).eval()
    with torch.no_grad():
        bn = model.pfn.norm
        bn.running_mean.uniform_(-0.5, 0.5)
        bn.running_var.uniform_(0.5, 2.0)
        bn.weight.uniform_(0.5, 1.5)
        bn.bias.uniform_(-0.5, 0.5)
        pts = cloud()
        want = model.pseudo_image([pts])[0]
        got = ref.pfn_scatter(pts, ref.pillarize(pts, len(pts), c), ref.fold_pfn(model.pfn), c, mask_after_relu)
    assert torch.allclose(got, want, atol=1e-5)


def test_topk_and_nms_gather_match_the_reference_decode():
    torch.manual_seed(1)
    c = cfg()
    model = PointPillars(c).eval()
    with torch.no_grad():
        out = model([cloud(seed=1)])
    from perceptnet.models.perceptnet import flatten_head

    cls, box, dirs, H, W = flatten_head(out, c)
    anchors = model.get_anchors(H, W)
    det = decode_detections(cls, box, dirs, anchors, score_threshold=0.0, nms_pre=300, nms_iou=0.01,
                            max_detections=40, dir_offset=c.dir_offset)
    cand = ref.anchor_topk(cls, box, dirs, anchors, 0.0, 300, c.dir_offset)
    nms = ref.rotated_nms_gather(cand, 0.01, 40, out["bev_features"], c)
    k = nms["keep"][: nms["n"]]
    assert torch.equal(cand["anchor"][k], det["anchor_idx"])
    assert torch.equal(cand["boxes"][k], det["boxes"]) and torch.equal(cand["scores"][k], det["scores"])
    assert torch.equal(nms["features"][: nms["n"]], gather_bev_features(out["bev_features"], det["boxes"], c))
    assert (nms["keep"][nms["n"]:] == -1).all() and len(det["boxes"]) > 5
