"""Versioned artifact paths: route each build to a dated directory under the configured roots."""

from datetime import datetime, timezone
from pathlib import Path

from .config_v6 import ConfigV6


ARTIFACT_TIMESTAMP_FORMAT = "%Y-%m-%d_%H%M%S_%fZ"


def new_artifact_version(prefix: str) -> str:
    """Return a UTC timestamped artifact version string for prefix."""
    return f"{prefix}_{datetime.now(timezone.utc):{ARTIFACT_TIMESTAMP_FORMAT}}"


def with_artifact_version(config: ConfigV6, version: str, *, dataset_dir: Path | None = None) -> ConfigV6:
    """Route new artifacts to a dated directory under each configured root."""
    if config.artifact_version is not None:
        if config.artifact_version != version:
            raise ValueError(f"Config already belongs to artifact version {config.artifact_version}.")
        return config

    output = str(Path(config.output_path or config.env.output_dir) / version)
    data_path = dataset_dir if dataset_dir is not None else Path(config.data.data_path) / version
    generated_path = dataset_dir if dataset_dir is not None else Path(config.generated_data_path or config.data.data_path) / version
    return config.update_from_dict({
        "artifact_version": version,
        "data": {"data_path": str(data_path)},
        "generated_data_path": str(generated_path),
        "output_path": output,
        "env": {"output_dir": output},
    })
