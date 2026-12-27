import hashlib
from math import isclose

import torch
from torch.utils.data import Subset, TensorDataset, random_split

from .config_v6 import DataConfig


SPLIT_NAMES = ("train", "validation", "test")
SPLIT_MANIFEST_NAME = "dataset_split.json"


def split_dataset(dataset: TensorDataset, config: DataConfig, seed: int):
    """Return V6 subsets and a manifest of their membership."""
    ratios = (config.train_split, config.val_split, config.test_split)
    manifest = {"strategy": config.split_strategy, "seed": seed}
    if config.split_strategy == "row_random":
        # Keep the original global RNG and floor-and-remainder rule for historical runs.
        train_size = int(config.train_split * len(dataset))
        val_size = int(config.val_split * len(dataset))
        test_size = len(dataset) - train_size - val_size
        subsets = random_split(dataset, [train_size, val_size, test_size])
        manifest["splits"] = {
            name: {"samples": len(subset)} for name, subset in zip(SPLIT_NAMES, subsets)
        }
        return subsets, manifest

    if any(not 0 <= ratio <= 1 for ratio in ratios) or not isclose(sum(ratios), 1.0):
        raise ValueError("The train, validation, and test split ratios must sum to 1.")

    if len(dataset.tensors) != 4 or dataset.tensors[3].ndim != 2 or dataset.tensors[3].shape[1] < 1:
        raise ValueError("Satellite grouping requires NORAD IDs in column 0 of the V6 extras tensor.")
    row_ids = dataset.tensors[3][:, 0]
    if not torch.all(torch.isfinite(row_ids) & (row_ids > 0) & (row_ids == row_ids.trunc())):
        raise ValueError("Cannot split the dataset because it contains invalid NORAD IDs.")

    satellite_ids, inverse = torch.unique(row_ids.to(torch.int64), return_inverse=True)
    satellites = satellite_ids.tolist()
    active_splits = [index for index, ratio in enumerate(ratios) if ratio > 0]
    if len(satellites) < len(active_splits):
        raise ValueError(
            f"The dataset has {len(satellites)} distinct NORAD IDs for "
            f"{len(active_splits)} requested splits. Each split needs at least one satellite."
        )

    # Rank distinct IDs independently of row order, sample counts, and Torch RNG state.
    hashes = [hashlib.sha256(f"{seed}:{norad_id}".encode("ascii")).digest() for norad_id in satellites]
    order = sorted(range(len(satellites)), key=hashes.__getitem__)
    groups = [[] for _ in SPLIT_NAMES]
    assignments = torch.empty_like(satellite_ids)
    start = 0
    for position, index in enumerate(active_splits):
        remaining = len(active_splits) - position - 1
        ideal_end = round(sum(ratios[:index + 1]) * len(satellites))
        end = min(max(ideal_end, start + 1), len(satellites) - remaining)
        ranks = order[start:end]
        groups[index] = sorted(satellites[rank] for rank in ranks)
        assignments[ranks] = index
        start = end

    row_assignments = assignments[inverse]
    subsets = [
        Subset(dataset, torch.where(row_assignments == index)[0].tolist())
        for index in range(len(SPLIT_NAMES))
    ]
    manifest["ratios"] = dict(zip(SPLIT_NAMES, ratios))
    manifest["splits"] = {
        name: {"samples": len(subset), "norad_ids": ids}
        for name, subset, ids in zip(SPLIT_NAMES, subsets, groups)
    }
    return subsets, manifest
