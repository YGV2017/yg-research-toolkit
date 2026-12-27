"""Exact recorded-configuration joins and explicitly gated research contrasts."""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from collections import defaultdict
from typing import Any

VERIFIED = "strict_verified"
OBSERVATIONAL = "recorded_config_observational"
VIEWS = (VERIFIED, OBSERVATIONAL)
IDENTITY_FIELDS = (
    "dataset_id", "target_identity", "formulation", "class_mapping_sha256",
    "split_fingerprint", "test_indices_sha256", "test_targets_sha256", "model",
    "hyperparameters_json", "hyperparameters_status", "training_protocol_json",
    "training_protocol_status",
)
SHARED_FIELDS = IDENTITY_FIELDS[:7]


def canonical(value: Any) -> str:
    """Serialize deterministically (sorted keys, compact separators, no NaN) for hashing and comparison."""
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)


def digest(value: Any) -> str:
    """SHA-256 hex digest of the canonical serialization of value."""
    return hashlib.sha256(canonical(value).encode()).hexdigest()


def context(entity: dict[str, Any], shared: bool = False) -> tuple[str, ...]:
    """Return the identity fields (full, or shared split/target fields only) that define an exact-match context."""
    return tuple(entity[name] for name in (SHARED_FIELDS if shared else IDENTITY_FIELDS))


def semantic_key(entity: dict[str, Any]) -> tuple[str, ...]:
    """Full semantic identity of a run record: context plus condition, regularizer, and seed."""
    return (*context(entity), entity["condition_id"], entity["regularizer_id"], entity["seed"])


def deduplicate(entities: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
    """Collapse identical aliases; quarantine every arm of a conflicting identity."""
    groups: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
    for item in entities:
        groups[semantic_key(item)].append(item)
    canonical_entities, aliases, conflicts = [], [], []
    for key, items in sorted(groups.items()):
        items.sort(key=lambda item: item["run_id"])
        semantic_id = digest(key)
        different = len({item["content_sha256"] for item in items}) > 1
        selected = None if different else items[0]
        for item in items:
            aliases.append({"run_id": item["run_id"], "canonical_run_id": selected["run_id"] if selected else "",
                            "semantic_id": semantic_id, "dedup_status": "conflict_quarantined" if different else
                            ("canonical" if item is selected else "identical_alias"),
                            "content_sha256": item["content_sha256"], "source_aliases_json": canonical(item["source_aliases"]),
                            "provenance_json": canonical(item["provenance"])})
        if different:
            conflicts.append({"dataset_id": items[0]["dataset_id"], "kind": "conflicting_semantic_identity",
                              "identity_sha256": semantic_id, "run_ids_json": canonical([item["run_id"] for item in items]),
                              "content_hashes_json": canonical([item["content_sha256"] for item in items]),
                              "resolution": "all_conflicting_arms_quarantined; no_latest_or_best_selection"})
        elif selected:
            canonical_entities.append(selected)
    return canonical_entities, aliases, conflicts


def unique_index(entities: list[dict[str, Any]]) -> dict[tuple[Any, ...], dict[str, Any]]:
    """Index records by semantic key, raising ValueError on duplicates so unresolved aliases cannot silently multiply joins."""
    result = {}
    for entity in entities:
        key = semantic_key(entity)
        if key in result:
            raise ValueError("Many-to-many risk: semantic aliases/conflicts were not resolved before joining")
        result[key] = entity
    return result


def arm_reasons(entity: dict[str, Any] | None, metric: str, view: str) -> list[str]:
    """List reasons a run record cannot enter a comparison for metric/view (missing identity, unverified validation, nonfinite metric, strict-view gates)."""
    if entity is None:
        return ["missing_arm_configuration"]
    reasons = []
    if any(entity[name] in {"", "unknown"} for name in SHARED_FIELDS):
        reasons.append("missing_target_or_split_identity")
    if entity["seed"] in {"", "unknown"}:
        reasons.append("missing_training_seed")
    if entity["run_flags"]:
        reasons.append("run_metadata_flags_require_review")
    validation = entity["validation"]
    if not validation.get("structural_validation_passed"):
        reasons.append("prediction_" + validation.get("status", "missing_input"))
    value = entity["metrics"][metric]
    if value["status"] != "computed" or value["value"] is None:
        reasons.append("metric_" + value["status"] + ":" + value.get("reason", ""))
    elif not math.isfinite(value["value"]):
        reasons.append("nonfinite_metric")
    if view == VERIFIED:
        if not validation.get("sample_identity_verified"):
            reasons.append("sample_identity_unverified")
        if validation.get("saved_prediction_mismatches", 0):
            reasons.append("saved_label_argmax_discrepancy")
        if entity["hyperparameters_status"] != "saved_explicit":
            reasons.append("effective_model_hyperparameters_unverified")
        if entity["training_protocol_status"] != "saved_explicit":
            reasons.append("effective_training_protocol_unverified")
        if entity["run_status"] != "completed_evidence":
            reasons.append("training_completion_unverified")
        if entity["cohort"] in {"target_integrity_flagged", "descriptive_pending_review"}:
            reasons.append("cohort_descriptive_only")
        if metric in {"training_seconds", "epochs_ran"}:
            hardware = json.loads(entity["hardware_json"])
            if entity["hardware_status"] != "saved_explicit" or not hardware.get("timing_definition"):
                reasons.append("efficiency_hardware_or_timing_definition_unverified")
    return reasons


def compare(method: dict[str, Any] | None, baseline: dict[str, Any] | None,
            metric: str, direction: str, view: str) -> tuple[dict[str, Any] | None, list[str]]:
    """Compare method vs baseline for one metric; returns (delta record, []) when the exact pair key matches and both arms pass gating, else (None, prefixed reasons)."""
    reasons = [f"{arm}:{reason}" for arm, entity in (("method", method), ("baseline", baseline))
               for reason in arm_reasons(entity, metric, view)]
    if method and baseline:
        if (*context(method), method["condition_id"], method["seed"]) != (*context(baseline), baseline["condition_id"], baseline["seed"]):
            reasons.append("exact_pair_key_mismatch")
        if view == VERIFIED and metric in {"training_seconds", "epochs_ran"} and method["hardware_json"] != baseline["hardware_json"]:
            reasons.append("efficiency_hardware_mismatch")
    if reasons:
        return None, reasons
    assert method is not None and baseline is not None
    raw = method["metrics"][metric]["value"] - baseline["metrics"][metric]["value"]
    benefit = raw if direction == "higher" else -raw if direction == "lower" else None
    return {"seed": method["seed"], "method_run_id": method["run_id"], "baseline_run_id": baseline["run_id"],
            "method_value": method["metrics"][metric]["value"], "baseline_value": baseline["metrics"][metric]["value"],
            "raw_delta": raw, "benefit_delta": benefit}, []


def summarize(records: list[dict[str, Any]], expected: list[str], value_name: str = "benefit_delta") -> dict[str, Any]:
    """Summarize per-seed comparison records against expected seeds; raises ValueError on duplicate seeds."""
    seeds = [record["seed"] for record in records]
    if len(set(seeds)) != len(seeds):
        raise ValueError("Duplicate training seed in one exact comparison context")
    common = sorted(set(seeds) & set(expected))
    rows = [record for record in records if record["seed"] in expected]
    values = [record[value_name] for record in rows if record.get(value_name) is not None]
    complete = set(common) == set(expected) and bool(expected)
    result = {"expected_seed_count": len(expected), "observed_seed_count": len(rows), "common_seeds_json": canonical(common),
              "missing_seeds_json": canonical(sorted(set(expected) - set(common))),
              "extra_observed_seeds_json": canonical(sorted(set(seeds) - set(expected))), "repetition_complete": complete,
              "status": "complete" if complete else "partial_seeds" if rows else "no_common_valid_seeds",
              "mean_effect": statistics.fmean(values) if values else None,
              "median_effect": statistics.median(values) if values else None,
              "paired_sd": statistics.stdev(values) if len(values) >= 2 else None,
              "seed_effects_json": canonical({record["seed"]: record.get(value_name) for record in rows})}
    for field in ("baseline_value", "method_value", "raw_delta", "benefit_delta"):
        available = [record[field] for record in rows if record.get(field) is not None]
        result["mean_" + field] = statistics.fmean(available) if available else None
    return result


def group_key(entity: dict[str, Any]) -> tuple[Any, ...]:
    return (context(entity), entity["model"], entity["regularizer_id"], entity["condition_id"])
