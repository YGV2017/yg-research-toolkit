from tle_dataset_toolkit.tle_index import find_latest_tle_before, find_tle_closest_epoch


def test_epoch_lookup():
    rows = [(1.0, "a1", "a2"), (2.0, "b1", "b2"), (3.0, "c1", "c2")]
    assert find_latest_tle_before(rows, 2.1) == ("b1", "b2")
    assert find_latest_tle_before(rows, 0.5) is None
    assert find_tle_closest_epoch(rows, 2.0) == ("b1", "b2")
