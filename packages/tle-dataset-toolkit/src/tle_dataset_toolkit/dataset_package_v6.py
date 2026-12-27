"""Dataset package records: verify built tensor files against their build config (settings + SHA-256)."""

import hashlib
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from .config_v6 import ConfigV6


def dataset_settings(config: ConfigV6) -> dict:
    """Record settings that determine the tensors and their interpretation."""
    return {
        "tle": config.tle.model_dump(exclude={"load_tle_data"}),
        "model": config.model.model_dump(include={
            "input_features", "target_time", "output_features", "extra_featurs", "sequence_length",
        }),
        "data": config.data.model_dump(exclude={
            "data_path", "dataset_prefix", "dataset_name", "batch_size", "num_workers",
            "split_strategy", "train_split", "val_split", "test_split",
        }),
    }


def read_dataset_record(dataset: Path, config: ConfigV6) -> dict:
    """Load and verify a built dataset: sidecar record must exist, match the config settings, and match the file SHA-256. Raises FileNotFoundError/ValueError otherwise."""
    record_path = dataset.with_suffix(".dataset.json")
    if not dataset.is_file() or not record_path.is_file():
        raise FileNotFoundError(f"Expected both {dataset} and {record_path} in the built dataset folder.")
    record = json.loads(record_path.read_text(encoding="utf-8"))
    if record["dataset_file"] != dataset.name or record["settings"] != dataset_settings(config):
        raise ValueError(f"Dataset settings in {record_path} differ from the current experiment config.")
    with dataset.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    if record["dataset_sha256"] != digest:
        raise ValueError(f"Dataset checksum differs from {record_path}.")
    return record


def record_built_dataset(dataset: Path, config: ConfigV6) -> dict:
    """Verify (or create) the sidecar .dataset.json record for a built dataset, binding it to the saved build config and artifact version."""
    record_path = dataset.with_suffix(".dataset.json")
    if record_path.exists():
        record = read_dataset_record(dataset, config)
        if record["dataset_version"] != config.artifact_version:
            raise ValueError(f"{record_path} belongs to a different build version.")
        return record

    built = ConfigV6.from_file(Path(config.output_path) / config.name)
    if (
        built.artifact_version != config.artifact_version
        or built.data.dataset_name != config.data.dataset_name
        or dataset_settings(built) != dataset_settings(config)
    ):
        raise ValueError(f"The saved build config does not describe {dataset}.")
    with dataset.open("rb") as file:
        digest = hashlib.file_digest(file, "sha256").hexdigest()
    record = {
        "dataset_version": built.artifact_version,
        "dataset_file": dataset.name,
        "dataset_sha256": digest,
        "build_seed": built.experiment.seed,
        "settings": dataset_settings(built),
    }
    with NamedTemporaryFile(mode="w", dir=record_path.parent, encoding="utf-8", delete=False) as file:
        json.dump(record, file, indent=2)
        temp = Path(file.name)
    temp.replace(record_path)
    return record
