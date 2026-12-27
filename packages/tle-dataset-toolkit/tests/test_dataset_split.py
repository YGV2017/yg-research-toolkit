import itertools

import pytest
import torch
from torch.utils.data import TensorDataset, random_split

from tle_dataset_toolkit.config_v6 import DataConfig
from tle_dataset_toolkit.dataset_split_v6 import split_dataset


def dataset_with_satellites(ids):
    ids = torch.tensor(ids, dtype=torch.float32)
    # Input features and targets are deliberately identical within each satellite.
    return TensorDataset(ids[:, None, None], torch.zeros_like(ids), ids[:, None], ids[:, None])


def test_whole_satellites_are_held_out_and_every_row_is_assigned():
    dataset = dataset_with_satellites(list(range(1, 21)) * 5)
    splits, manifest = split_dataset(dataset, DataConfig(), seed=42)

    assert sorted(index for split in splits for index in split.indices) == list(range(len(dataset)))
    groups = []
    for subset, details in zip(splits, manifest["splits"].values()):
        satellite_ids = set(dataset.tensors[3][subset.indices, 0].int().tolist())
        assert satellite_ids == set(details["norad_ids"])
        groups.append(satellite_ids)
    assert all(a.isdisjoint(b) for a, b in itertools.combinations(groups, 2))
    assert [len(group) for group in groups] == [16, 2, 2]


def test_membership_is_stable_when_window_counts_or_row_order_change():
    original_ids = list(range(1, 21))
    reversed_ids = list(reversed(original_ids)) + [3, 3, 1, 19]

    def memberships(ids):
        _, manifest = split_dataset(dataset_with_satellites(ids), DataConfig(), seed=42)
        return [part["norad_ids"] for part in manifest["splits"].values()]

    assert memberships(original_ids) == memberships(reversed_ids)


def test_three_satellites_allow_one_per_split_but_two_do_not():
    splits, _ = split_dataset(dataset_with_satellites([10, 20, 30]), DataConfig(), seed=42)
    assert [len(split) for split in splits] == [1, 1, 1]
    with pytest.raises(ValueError, match="2 distinct NORAD IDs"):
        split_dataset(dataset_with_satellites([10, 10, 20, 20]), DataConfig(), seed=42)


@pytest.mark.parametrize("ids", [[0, 1, 2], [1, 2.5, 3], [1, 2, float("nan")]])
def test_invalid_norad_ids_are_rejected(ids):
    with pytest.raises(ValueError, match="invalid NORAD IDs"):
        split_dataset(dataset_with_satellites(ids), DataConfig(), seed=42)


def test_grouped_split_rejects_invalid_ratios():
    with pytest.raises(ValueError, match="must sum to 1"):
        split_dataset(dataset_with_satellites([1, 2, 3]), DataConfig(test_split=0.2), seed=42)


def test_historical_strategy_reproduces_the_legacy_row_split():
    dataset = dataset_with_satellites(list(range(1, 21)) * 5)
    torch.manual_seed(42)
    expected = random_split(dataset, [80, 10, 10])
    torch.manual_seed(42)
    actual, _ = split_dataset(dataset, DataConfig(split_strategy="row_random"), seed=42)
    assert [part.indices for part in actual] == [part.indices for part in expected]
