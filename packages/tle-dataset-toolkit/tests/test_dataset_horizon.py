import numpy as np
import pytest
from tle_dataset_toolkit.dataset_horizon_v6 import last_input_target_indices


@pytest.mark.parametrize("day", [1, 21, 30])
def test_latest_real_target_within_horizon(day):
    epochs = np.array([0.0, day - 1.0, day - 0.25, float(day), day + 0.01])
    assert last_input_target_indices(epochs, np.arange(len(epochs)), day)[0] == 3
    assert last_input_target_indices(epochs, np.array([0, 1, 2, 4]), day)[0] == 2
    assert last_input_target_indices(epochs, np.array([0, 1, 4]), day)[0] == -1


def test_target_search_handles_no_real_tles():
    targets = last_input_target_indices(np.array([0.0, 1.0]), np.array([], dtype=int), 1)
    assert targets.tolist() == [-1, -1]
