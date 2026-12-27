"""Dataset completion cache for the Phase 3 notebook (no training dependencies)."""

from __future__ import annotations

import hashlib
import json
import os
import tempfile
import warnings
from datetime import UTC, datetime
from pathlib import Path
from typing import Any


def dataset_fingerprint(
    run_configs: list[dict[str, Any]], training_settings: dict[str, Any],
) -> str:
    """Identify experiments and training settings, independently of execution hardware."""
    settings = dict(training_settings)
    for key in (
        "stage3_manifest_path", "max_runs", "overwrite",
        "accelerator", "devices", "num_workers",
        "enable_plots", "show_plots", "show_progress", "show_lightning_progress",
        "show_run_phase_logs", "progress_log_interval",
    ):
        settings.pop(key, None)
    runs = sorted(json.dumps(run, sort_keys=True) for run in run_configs)
    payload = json.dumps({"runs": runs, "settings": settings}, sort_keys=True)
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


class Stage4DatasetProgress:
    """Persist only datasets whose selected runs have all finished successfully."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self.datasets: dict[str, dict[str, Any]] = {}
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(payload, dict)
                or payload.get("version") != 1
                or not isinstance(payload.get("datasets"), dict)
                or not all(isinstance(value, dict) for value in payload["datasets"].values())
            ):
                raise ValueError("Invalid dataset progress format")
            self.datasets = payload["datasets"]
        except FileNotFoundError:
            pass
        except (OSError, ValueError) as exc:
            warnings.warn(f"Ignoring dataset progress file {path}: {exc}", stacklevel=2)

    def is_complete(self, dataset_id: int, fingerprint: str) -> bool:
        """True only when this dataset is recorded completed under exactly this fingerprint."""
        record = self.datasets.get(str(dataset_id), {})
        return record.get("status") == "completed" and record.get("fingerprint") == fingerprint

    def invalidate(self, dataset_id: int) -> None:
        """Clear old completion before a changed or explicitly overwritten run starts."""
        if self.datasets.pop(str(dataset_id), None) is not None:
            self._save()

    def record_completion(
        self, dataset_id: int, fingerprint: str, summary: dict[str, Any],
    ) -> bool:
        """Record completion only when every requested run is completed/skipped and none failed; returns whether the completion was recorded."""
        results = summary.get("results", [])
        requested = summary["runs_requested"]
        if (
            requested <= 0
            or summary["runs_failed"] != 0
            or len(results) != requested
            or not all(result.get("status") in {"completed", "skipped_existing"} for result in results)
        ):
            return False
        self.datasets[str(dataset_id)] = {
            "status": "completed",
            "fingerprint": fingerprint,
            "fingerprint_version": 2,
            "runs_requested": requested,
            "completed_at": datetime.now(UTC).isoformat(),
        }
        self._save()
        return True

    def _save(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        temporary_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                mode="w", encoding="utf-8", dir=self.path.parent,
                prefix=self.path.name + ".", suffix=".tmp", delete=False,
            ) as file:
                temporary_path = Path(file.name)
                json.dump({"version": 1, "datasets": self.datasets}, file, indent=2)
                file.flush()
                os.fsync(file.fileno())
            os.replace(temporary_path, self.path)
        finally:
            if temporary_path is not None:
                temporary_path.unlink(missing_ok=True)
