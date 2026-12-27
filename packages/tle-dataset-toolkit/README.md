# TLE Dataset Toolkit

Research utilities by Yoav Gvili for handling satellite two-line element (TLE)
records and preparing satellite forecasting datasets without leakage between
train and test satellites. Experimental code, provided as released below.

## Features

- Group chronological TLE records by satellite with `TLEProcessor`.
- Build a sorted per-satellite TLE index and look up TLEs by epoch
  (`tle_index`).
- Select the last observed forecasting target within a horizon relative to a
  final input epoch (`last_input_target_indices`).
- Split PyTorch tensor datasets by whole NORAD catalog identifiers, with
  stable seeded group membership and a train/validation/test manifest
  (`split_dataset`).
- Record dataset configuration and SHA-256 checksums (`dataset_package_v6`)
  and resolve artifact paths (`artifact_paths_v6`) to validate built tensors
  against the configuration their consumers expect.

## Installation

Python 3.12 or later. Install PyTorch for your CPU or CUDA environment as
needed, then, from this directory:

```sh
python -m pip install .
```

## Examples

Find the latest observed target within a two-day forecast interval, using
sorted epochs measured in days:

```python
import numpy as np
from tle_dataset_toolkit import last_input_target_indices

epochs = np.array([0.0, 0.8, 1.8, 2.1])
print(last_input_target_indices(epochs, np.arange(len(epochs)), horizon_days=2))
```

Split a synthetic four-tensor dataset by distinct satellites. The first
column of the fourth (extras) tensor contains a positive integer NORAD id:

```python
import torch
from torch.utils.data import TensorDataset
from tle_dataset_toolkit import DataConfig, split_dataset

ids = torch.arange(1, 21, dtype=torch.float32).repeat(2)
data = TensorDataset(ids[:, None, None], torch.zeros_like(ids), ids[:, None], ids[:, None])
subsets, manifest = split_dataset(data, DataConfig(), seed=42)
print(manifest)
```

## Modules

| Module | Purpose |
| --- | --- |
| `tle_processor` | Group and structure TLE DataFrames |
| `tle_index` | Sorted per-satellite index and epoch lookup |
| `dataset_horizon_v6` | Causal forecasting-target selection |
| `dataset_split_v6` | Hold out whole NORAD identifiers |
| `config_v6`, `dataset_package_v6`, `artifact_paths_v6` | Configuration, checksums, artifact paths |

## Limitations

Supply your own appropriately licensed TLE records; none are included. The
group split holds out satellite identifiers — it is not a chronological
holdout, so add one when your evaluation needs it, and use a TLE available at
the forecast origin for a causal baseline. Tensor conventions (including the
NORAD id in the extras tensor) are those of the author's research code;
validate any generated data against your forecast task and coordinate system
before drawing conclusions from it.

## Tests

```sh
python -m pip install ".[test]"
python -m pytest -q
```

Tests use synthetic tensors and epochs only; no remote data source is used.

## License and support

Copyright (c) 2025-2026 Yoav Gvili. Released under the [MIT License](LICENSE).

This is an experimental research-code release, provided **AS IS**, without
warranty of any kind and without liability to the extent permitted by the MIT
License. No technical support, maintenance, updates, bug fixes, or security
fixes are provided, now or in the future, and no response to issues or pull
requests is promised. Users are responsible for validating the code and any
results for their intended use.
