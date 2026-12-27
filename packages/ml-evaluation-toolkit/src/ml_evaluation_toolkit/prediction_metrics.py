"""Bounded prediction validation and metrics under the frozen Step 3 definitions."""

from __future__ import annotations

import math
import tempfile
from collections import Counter
from pathlib import Path
from typing import Any, BinaryIO

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score


class PredictionFailure(ValueError):
    def __init__(self, reason: str, **details: Any) -> None:
        super().__init__(reason)
        self.reason, self.details = reason, details


def _integer_labels(values: np.ndarray, classes: int, name: str) -> np.ndarray:
    if not np.isfinite(values).all() or not np.equal(values, np.floor(values)).all():
        raise PredictionFailure(f"nonfinite_or_noninteger_{name}")
    if np.any(values < 0) or np.any(values >= classes):
        raise PredictionFailure(f"out_of_range_{name}")
    return values.astype(np.int64)


def _ratio(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.divide(a, b, out=np.zeros_like(a, dtype=float), where=b != 0)


def calculate_predictions(
    stream: BinaryIO,
    classes: list[str],
    expected_targets: np.ndarray,
    expected_indices: list[str],
    definitions: dict[str, Any],
    scratch: Path,
    chunk_rows: int = 4096,
    memory_bytes: int = 64 * 1024 * 1024,
) -> dict[str, Any]:
    """Stream CSV; keep exact ROC scores in bounded RAM or a temporary memory map."""
    k, n = len(classes), len(expected_targets)
    if k < 2 or n == 0 or len(expected_indices) != n:
        raise PredictionFailure("invalid_expected_class_or_sample_context", classes=k, expected_rows=n)
    if chunk_rows < 1 or memory_bytes < 1:
        raise ValueError("Chunk and memory limits must be positive")
    scratch.mkdir(parents=True, exist_ok=True)
    mapping = None
    mapped_path: Path | None = None
    if n * k * 8 <= memory_bytes:
        scores = np.empty((n, k), dtype=np.float64)
    else:
        with tempfile.NamedTemporaryFile(prefix="step4_scores_", suffix=".bin", dir=scratch, delete=False) as handle:
            mapped_path = Path(handle.name)
        mapping = np.memmap(mapped_path, dtype=np.float64, mode="w+", shape=(n, k))
        scores = mapping
    true = np.empty(n, dtype=np.int64)
    predicted = np.empty(n, dtype=np.int64)
    saved = np.empty(n, dtype=np.int64)
    support = np.zeros(k, dtype=np.int64)
    predicted_counts = np.zeros(k, dtype=np.int64)
    correct_counts = np.zeros(k, dtype=np.int64)
    confusion: Counter[int] = Counter()
    bin_counts = {b: np.zeros(b, dtype=np.int64) for b in (10, 15, 20)}
    bin_correct = {b: np.zeros(b, dtype=np.int64) for b in (10, 15, 20)}
    bin_conf = {b: np.zeros(b) for b in (10, 15, 20)}
    probability_policy = definitions["probability_policy"]
    probability_columns = [f"prob_class_{i}" for i in range(k)]
    offset, mismatch, tie_mismatch, near_tie_mismatch = 0, 0, 0, 0
    mismatch_examples = []
    row_ids_present = False
    maximum_sum_error = 0.0
    nll_sum, brier_sum = 0.0, 0.0
    nll_legacy64, nll_legacy32 = 0.0, 0.0
    parser = None
    try:
        # Default float precision preserves serialized binary64 ordering near ties.
        effective_chunk_rows = min(chunk_rows, max(1, memory_bytes // (8 * k * 5)))
        parser = pd.read_csv(stream, chunksize=effective_chunk_rows, dtype={"row_index": str})
        for frame in parser:
            actual_probability_columns = [name for name in frame if name.startswith("prob_class_")]
            if set(actual_probability_columns) != set(probability_columns) or not {"y_true", "y_pred"} <= set(frame):
                raise PredictionFailure("prediction_schema_or_class_mapping_mismatch", columns=list(frame.columns), expected_classes=k)
            end = offset + len(frame)
            if end > n:
                raise PredictionFailure("too_many_prediction_rows", expected=n, observed_at_least=end)
            p = frame[probability_columns].to_numpy(dtype=np.float64)
            y = _integer_labels(frame["y_true"].to_numpy(dtype=float), k, "y_true")
            original = _integer_labels(frame["y_pred"].to_numpy(dtype=float), k, "y_pred")
            if not np.array_equal(y, expected_targets[offset:end]):
                raise PredictionFailure("saved_targets_order_mismatch", start_row=offset)
            if not np.isfinite(p).all():
                raise PredictionFailure("nonfinite_probabilities", start_row=offset)
            if np.any(p < 0) or np.any(p > 1):
                raise PredictionFailure("probabilities_outside_unit_interval", start_row=offset)
            error = np.abs(p.sum(axis=1) - 1.0)
            maximum_sum_error = max(maximum_sum_error, float(error.max(initial=0.0)))
            if np.any(error > probability_policy["row_sum_absolute_tolerance"]):
                raise PredictionFailure("probability_row_sums_invalid", max_error=maximum_sum_error)
            row_ids_present = "row_index" in frame
            if row_ids_present and frame["row_index"].tolist() != expected_indices[offset:end]:
                raise PredictionFailure("explicit_sample_ids_order_mismatch", start_row=offset)
            pred = np.argmax(p, axis=1)
            confidence = p[np.arange(len(p)), pred]
            matches = pred == y
            wrong = np.flatnonzero(original != pred)
            mismatch += len(wrong)
            margins = confidence[wrong] - p[wrong, original[wrong]]
            tie_mismatch += int(np.sum(margins == 0))
            near_tie_mismatch += int(np.sum((margins > 0) & (margins <= 16 * np.finfo(float).eps)))
            for pos, margin in zip(wrong, margins, strict=True):
                if len(mismatch_examples) < 20:
                    mismatch_examples.append({"row_position": offset + int(pos), "y_true": int(y[pos]),
                                              "saved_y_pred": int(original[pos]), "canonical_argmax": int(pred[pos]),
                                              "probability_margin": float(margin), "exact_tie": bool(margin == 0)})
            true[offset:end], predicted[offset:end], saved[offset:end], scores[offset:end] = y, pred, original, p
            support += np.bincount(y, minlength=k)
            predicted_counts += np.bincount(pred, minlength=k)
            correct_counts += np.bincount(y[matches], minlength=k)
            keys, values = np.unique(y * k + pred, return_counts=True)
            confusion.update({int(key): int(value) for key, value in zip(keys, values, strict=True)})
            true_scores = p[np.arange(len(p)), y]
            nll_sum += float(-np.log(np.maximum(true_scores, probability_policy["nll_floor"])).sum())
            nll_legacy64 += float(-np.log(np.clip(true_scores, np.finfo(np.float64).eps, 1 - np.finfo(np.float64).eps)).sum())
            nll_legacy32 += float(-np.log(np.clip(true_scores, np.finfo(np.float32).eps, 1 - np.finfo(np.float32).eps)).sum())
            squared_errors = np.square(p)
            squared_errors[np.arange(len(p)), y] = np.square(true_scores - 1)
            brier_sum += float(squared_errors.sum())
            for bins in bin_counts:
                positions = np.searchsorted(np.arange(1, bins + 1) / bins, confidence, side="left")
                bin_counts[bins] += np.bincount(positions, minlength=bins)
                bin_correct[bins] += np.bincount(positions, weights=matches.astype(int), minlength=bins).astype(np.int64)
                bin_conf[bins] += np.bincount(positions, weights=confidence, minlength=bins)
            offset = end
        if offset != n:
            raise PredictionFailure("too_few_prediction_rows", expected=n, observed=offset)
        precision, recall = _ratio(correct_counts, predicted_counts), _ratio(correct_counts, support)
        f1 = _ratio(2 * correct_counts, support + predicted_counts)
        accuracy = float(correct_counts.sum() / n)
        present = support > 0
        observed = (support + predicted_counts) > 0
        metrics: dict[str, dict[str, Any]] = {}

        def put(name: str, value: float | None, status: str = "computed", reason: str = "") -> None:
            metrics[name] = {"value": value, "status": status, "reason": reason}

        put("accuracy", accuracy)
        put("balanced_accuracy", float(recall[present].mean()))
        put("observed_labels_macro_f1", float(f1[observed].mean()))
        for name, vector in (("precision", precision), ("recall", recall), ("f1", f1)):
            put(f"macro_{name}", float(vector.mean()))
            put(f"weighted_{name}", float(np.dot(vector, support) / n))
            put(f"micro_{name}", accuracy)
            put(f"binary_{name}", float(vector[1]) if k == 2 else None,
                "computed" if k == 2 else "not_applicable", "" if k == 2 else "requires_two_saved_classes")
        put("nll", nll_sum / n)
        put("brier_score", brier_sum / n)
        calibration = []
        for bins, count in bin_counts.items():
            bin_accuracy = _ratio(bin_correct[bins], count)
            mean_confidence = _ratio(bin_conf[bins], count)
            ece = float((count / n * np.abs(bin_accuracy - mean_confidence)).sum())
            put("ece" if bins == 10 else f"ece_{bins}", ece)
            for pos in range(bins):
                calibration.append({"bins": bins, "bin_index": pos, "lower": pos / bins, "upper": (pos + 1) / bins,
                                    "count": int(count[pos]), "correct": int(bin_correct[bins][pos]),
                                    "mean_confidence": float(mean_confidence[pos]) if count[pos] else None,
                                    "accuracy": float(bin_accuracy[pos]) if count[pos] else None})
        if k == 2 and present.all():
            put("binary_roc_auc", float(roc_auc_score(true, scores[:, 1])))
            put("binary_average_precision", float(average_precision_score(true, scores[:, 1])))
        else:
            for name in ("binary_roc_auc", "binary_average_precision"):
                put(name, None, "undefined" if k == 2 else "not_applicable",
                    "absent_test_class" if k == 2 else "requires_two_saved_classes")
        if k > 2 and present.all():
            # Per-class binary calls implement the locked OVR definition without renormalization.
            put("macro_ovr_roc_auc", float(np.mean([roc_auc_score(true == index, scores[:, index]) for index in range(k)])))
        else:
            put("macro_ovr_roc_auc", None, "undefined" if k > 2 else "not_applicable",
                "absent_saved_test_classes" if k > 2 else "requires_more_than_two_saved_classes")
        per_class = [{"class_index": i, "original_label": str(classes[i]), "support": int(support[i]),
                      "predicted_count": int(predicted_counts[i]), "true_positive": int(correct_counts[i]),
                      "precision": float(precision[i]), "recall": float(recall[i]), "f1": float(f1[i]),
                      "absent_true_support": bool(support[i] == 0), "absent_predicted_support": bool(predicted_counts[i] == 0)} for i in range(k)]
        saved_accuracy = float(np.mean(true == saved))
        saved_support = np.bincount(saved, minlength=k)
        saved_tp = np.bincount(true[true == saved], minlength=k)
        saved_f1 = _ratio(2 * saved_tp, support + saved_support)
        saved_observed = (support + saved_support) > 0
        validation = {"status": "passed" if mismatch == 0 else "passed_with_argmax_discrepancy",
                      "rows": n, "classes": k, "probability_max_sum_error": maximum_sum_error,
                      "saved_prediction_mismatches": mismatch, "exact_tie_mismatches": tie_mismatch,
                      "near_tie_mismatches": near_tie_mismatch, "mismatch_examples": mismatch_examples,
                      "saved_target_order_matches": True, "prediction_row_ids_present": row_ids_present,
                      "sample_identity": "explicit_index_order_verified" if row_ids_present else "not_independently_verified_no_prediction_row_ids",
                      "sample_identity_verified": row_ids_present, "structural_validation_passed": True,
                      "per_class_status": "computed", "probability_parser": "pandas_C_round_trip_binary64",
                      "absent_test_classes": int(np.sum(~present)), "score_storage": "memory_map" if mapping is not None else "bounded_memory"}
        return {"metrics": metrics, "validation": validation, "per_class": per_class, "calibration": calibration,
                "confusion": [{"true_class_index": key // k, "predicted_class_index": key % k, "count": count}
                              for key, count in sorted(confusion.items())],
                "legacy_policy_checks": {"saved_label_accuracy": saved_accuracy,
                                         "nll_float64_epsilon": nll_legacy64 / n,
                                         "nll_float32_epsilon": nll_legacy32 / n,
                                         "saved_label_observed_macro_f1": float(saved_f1[saved_observed].mean()),
                                         "canonical_observed_macro_f1": float(f1[observed].mean())}}
    finally:
        if parser is not None:
            parser.close()
        if mapping is not None:
            mapping.flush()
            mapping._mmap.close()
        if mapped_path is not None:
            mapped_path.unlink(missing_ok=True)


def metric_discrepancies(legacy: dict[str, Any], calculated: dict[str, Any]) -> list[dict[str, Any]]:
    """Return per-metric discrepancies between legacy and recalculated metric dictionaries."""
    results = []
    for name in ("accuracy", "balanced_accuracy", "macro_f1", "nll", "brier_score", "ece"):
        original = legacy.get(name)
        metric = calculated.get("metrics", {}).get(name, {})
        value = metric.get("value")
        difference = float(value - original) if isinstance(original, (int, float)) and math.isfinite(original) and value is not None else None
        if difference is None:
            reason = "missing_original_or_recalculated_value"
        elif abs(difference) <= 1e-8:
            reason = "agrees_within_1e-8_reporting_tolerance"
        elif name == "macro_f1" and abs(calculated.get("legacy_policy_checks", {}).get("saved_label_observed_macro_f1", -1) - original) <= 1e-8:
            reason = "saved_label_observed_class_policy_vs_full_saved_class_universe"
        elif name == "nll" and any(abs(calculated.get("legacy_policy_checks", {}).get(key, -1) - original) <= 1e-7
                                   for key in ("nll_float64_epsilon", "nll_float32_epsilon")):
            reason = "locked_1e-15_floor_vs_reproduced_legacy_machine_epsilon_clipping"
        elif calculated.get("validation", {}).get("saved_prediction_mismatches", 0):
            reason = "canonical_argmax_vs_saved_prediction_difference"
        else:
            reason = "numeric_or_legacy_definition_difference_requires_review"
        results.append({"metric": name, "original_value": original, "recalculated_value": value,
                        "difference": difference, "reason": reason})
    return results
