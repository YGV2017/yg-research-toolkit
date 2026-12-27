"""Edge cases for config round-trip, package records, and index lookup."""
from pathlib import Path

import pytest

from tle_dataset_toolkit.artifact_paths_v6 import new_artifact_version
from tle_dataset_toolkit.config_v6 import ConfigV6
from tle_dataset_toolkit.dataset_package_v6 import read_dataset_record
from tle_dataset_toolkit.tle_index import find_latest_tle_before


def test_new_artifact_version_has_prefix_and_timestamp():
    version = new_artifact_version("build")
    assert version.startswith("build_")
    assert version.endswith("Z")


def test_config_json_round_trip(tmp_path):
    path = tmp_path / "config.json"
    config = ConfigV6()
    config.to_file(str(path))
    assert ConfigV6.from_file(str(path)).model_dump() == config.model_dump()


def test_read_dataset_record_missing_files(tmp_path):
    with pytest.raises(FileNotFoundError):
        read_dataset_record(tmp_path / "missing.pt", ConfigV6())


def test_find_latest_tle_before_empty_index():
    assert find_latest_tle_before([], 1.0) is None
