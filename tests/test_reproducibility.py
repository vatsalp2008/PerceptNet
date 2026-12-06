"""Training randomness depends only on the seed (ADR-009): not on DataLoader workers, the order
they work in, or how often a job was stopped and resumed."""

import hashlib
from pathlib import Path

import numpy as np
import pytest
import torch
from torch.utils.data import DataLoader

from perceptnet.data.gt_sampling import GTSampler, build_gt_database
from perceptnet.data.kitti_dataset import EpochSampler, KITTIDataset, frame_number
from perceptnet.utils import RNG_STREAMS, sample_rng

FIXTURE = Path(__file__).parent / "fixtures" / "mini_kitti"
AUG = {"flip_prob": 0.5, "rot_range": (-0.785, 0.785), "scale_range": (0.95, 1.05),
       "point_dropout_prob": 0.5, "point_dropout_max": 0.6}


def test_sample_rng_is_a_pure_function_of_its_key():
    draw = lambda *k: sample_rng(*k).random(4).tolist()                     # noqa: E731
    assert draw(0, 3, 7, "augment") == draw(0, 3, 7, "augment")
    keys = [(0, 3, 7, "augment"), (1, 3, 7, "augment"), (0, 4, 7, "augment"), (0, 3, 8, "augment"),
            (0, 3, 7, "gt_sampling")]
    assert len({tuple(draw(*k)) for k in keys}) == len(keys)                # every part of the key matters
    assert len(set(RNG_STREAMS.values())) == len(RNG_STREAMS)


def test_epoch_sampler_order_depends_on_seed_and_epoch_only():
    s = EpochSampler(10, seed=3)
    first = list(s)
    assert all(e == 0 for e, _ in first) and sorted(i for _, i in first) == list(range(10))
    s.set_epoch(1)
    second = list(s)
    assert [i for _, i in second] != [i for _, i in first] and all(e == 1 for e, _ in second)
    again = EpochSampler(10, seed=3)
    again.set_epoch(1)
    assert list(again) == second                                            # a fresh process agrees
    assert [i for _, i in EpochSampler(4, shuffle=False)] == [0, 1, 2, 3]


def test_frame_number():
    assert frame_number("000123") == 123
    assert frame_number("seq_a") == frame_number("seq_a") != frame_number("seq_b")


@pytest.fixture()
def sampler(tmp_path):
    ds = KITTIDataset(FIXTURE, load_image=False)
    build_gt_database(ds, tmp_path / "gt_database", tmp_path / "dbinfos.pkl", log_every=0)
    return GTSampler(tmp_path / "dbinfos.pkl", ds.classes, {"Car": 5, "Pedestrian": 3, "Cyclist": 3}, seed=0)


def augmented(sampler, seed=0):
    return KITTIDataset(FIXTURE, load_image=False, augment=True, gt_sampler=sampler, augment_cfg=AUG, seed=seed)


def digest(sample) -> str:
    h = hashlib.sha256()
    for k in ("points", "boxes_3d", "labels"):
        h.update(sample[k].numpy().tobytes())
    return h.hexdigest()


def test_epoch_keyed_samples_repeat_exactly_and_differ_across_epochs(sampler):
    ds = augmented(sampler)
    assert digest(ds[(0, 0)]) == digest(ds[(0, 0)])                         # no hidden state consumed
    assert digest(ds[(0, 0)]) != digest(ds[(1, 0)])
    assert digest(ds[(0, 0)]) != digest(augmented(sampler, seed=1)[(0, 0)])
    ds[0]                                                                   # plain index: own streams
    assert digest(ds[(0, 0)]) == digest(augmented(sampler)[(0, 0)])


def first(batch):                                   # module level: workers may be spawned, not forked
    return batch[0]


def epoch_digests(sampler, epochs, workers):
    ds = augmented(sampler)
    loader = DataLoader(ds, batch_size=1, sampler=EpochSampler(len(ds), seed=0), num_workers=workers,
                        collate_fn=first, persistent_workers=workers > 0)
    out = {}
    for epoch in epochs:
        loader.sampler.set_epoch(epoch)
        out[epoch] = [digest(s) for s in loader]
    return out


@pytest.mark.parametrize("workers", [0, 2])
def test_resumed_run_sees_the_same_data_as_an_uninterrupted_one(sampler, workers):
    uninterrupted = epoch_digests(sampler, [0, 1, 2], workers)
    resumed = epoch_digests(sampler, [2], workers)                          # a new job starting at epoch 2
    assert resumed[2] == uninterrupted[2]
    assert uninterrupted[0] != uninterrupted[1]
    assert epoch_digests(sampler, [1], 0)[1] == uninterrupted[1]            # same data with or without workers


def test_gt_sampling_and_augmentation_streams_are_independent():
    a = sample_rng(0, 0, 5, "gt_sampling").integers(0, 2 ** 31, 8)
    b = sample_rng(0, 0, 5, "augment").integers(0, 2 ** 31, 8)
    assert not np.array_equal(a, b)
    assert torch.equal(torch.as_tensor(a), torch.as_tensor(sample_rng(0, 0, 5, "gt_sampling").integers(0, 2 ** 31, 8)))


def test_config_overrides_parse_yaml_and_reject_typos():
    from perceptnet.utils import apply_overrides

    cfg = {"dataset": {"train_split": "train"}, "loss": {"box_weight": 2.0}}
    apply_overrides(cfg, ["dataset.train_split=train_core", "loss.box_weight=1.5", "+loss.extra=[1, 2]"])
    assert cfg == {"dataset": {"train_split": "train_core"}, "loss": {"box_weight": 1.5, "extra": [1, 2]}}
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["loss.box_wieght=1.0"])                    # typo in a setting
    with pytest.raises(KeyError):
        apply_overrides(cfg, ["los.box_weight=1.0"])                     # typo in a section
    with pytest.raises(ValueError):
        apply_overrides(cfg, ["loss.box_weight"])


def test_rng_state_restores_after_loading_onto_another_device(tmp_path):
    """Training loads checkpoints with map_location on its device; the RNG state comes along."""
    import pytest

    from perceptnet.training import restore_rng_state, rng_state

    device = "cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else None)
    if device is None:
        pytest.skip("needs a second device to move the state to")
    torch.manual_seed(123)
    torch.save({"rng": rng_state()}, tmp_path / "s.pth")
    expected = torch.rand(3)
    state = torch.load(tmp_path / "s.pth", map_location=device)["rng"]
    assert state["torch"].device.type == device                    # what resuming used to trip over
    restore_rng_state(state)
    assert torch.equal(torch.rand(3), expected)
