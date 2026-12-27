import numpy as np


def last_input_target_indices(
    epochs: np.ndarray, real_indices: np.ndarray, horizon_days: int
) -> np.ndarray:
    """Find the latest real TLE in (horizon_days - 1, horizon_days] from each epoch."""
    targets = np.full(len(epochs), -1, dtype=np.intp)
    if real_indices.size == 0:
        return targets

    latest = np.searchsorted(epochs[real_indices], epochs + horizon_days, side="right") - 1
    candidates = real_indices[latest.clip(min=0)]
    eligible = (latest >= 0) & (epochs[candidates] - epochs > horizon_days - 1)
    targets[eligible] = candidates[eligible]
    return targets
