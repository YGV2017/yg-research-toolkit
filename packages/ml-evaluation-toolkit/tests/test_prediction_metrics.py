from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from ml_evaluation_toolkit.prediction_metrics import (
    PredictionFailure,
    calculate_predictions,
)
from ml_evaluation_toolkit.metric_definitions import metric_definitions


def calculate(tmp_path: Path, probabilities: list[list[float]], true: list[int], saved: list[int] | None = None,
              chunk_rows: int = 4096, memory_bytes: int = 64 * 1024 * 1024, row_ids: list[str] | None = None) -> dict:
    p = np.asarray(probabilities)
    frame = pd.DataFrame(p, columns=[f"prob_class_{i}" for i in range(p.shape[1])])
    frame.insert(0, "y_pred", saved if saved is not None else p.argmax(axis=1))
    frame.insert(0, "y_true", true)
    if row_ids is not None:
        frame["row_index"] = row_ids
    return calculate_predictions(io.BytesIO(frame.to_csv(index=False).encode()), [str(i) for i in range(p.shape[1])],
                                 np.asarray(true), [str(i) for i in range(len(true))], metric_definitions(), tmp_path,
                                 chunk_rows, memory_bytes)


def test_hand_calculated_binary_metrics_and_calibration(tmp_path: Path) -> None:
    result = calculate(tmp_path, [[0.8, 0.2], [0.6, 0.4], [0.1, 0.9]], [0, 1, 1])
    values = {name: value["value"] for name, value in result["metrics"].items()}
    assert values["accuracy"] == pytest.approx(2 / 3)
    assert values["balanced_accuracy"] == pytest.approx(0.75)
    assert values["macro_f1"] == pytest.approx(2 / 3)
    assert values["macro_precision"] == pytest.approx(0.75)
    assert values["weighted_precision"] == pytest.approx(5 / 6)
    assert values["macro_recall"] == pytest.approx(0.75)
    assert values["nll"] == pytest.approx(-np.log([0.8, 0.4, 0.9]).mean())
    assert values["brier_score"] == pytest.approx((0.08 + 0.72 + 0.02) / 3)
    assert values["ece"] == pytest.approx(0.3)
    assert values["binary_roc_auc"] == 1
    assert values["binary_average_precision"] == 1
    assert sum(item["count"] for item in result["confusion"]) == 3
    assert result["validation"]["sample_identity_verified"] is False


def test_absent_saved_class_is_zero_in_full_universe_f1(tmp_path: Path) -> None:
    result = calculate(tmp_path, [[0.6, 0.4, 0], [0.3, 0.7, 0]], [0, 1])
    assert result["metrics"]["macro_f1"]["value"] == pytest.approx(2 / 3)
    assert result["metrics"]["observed_labels_macro_f1"]["value"] == 1
    assert result["metrics"]["macro_ovr_roc_auc"]["status"] == "undefined"
    assert result["per_class"][2]["support"] == 0
    assert result["per_class"][2]["f1"] == 0


def test_exact_tie_retains_saved_prediction_and_uses_first_argmax(tmp_path: Path) -> None:
    result = calculate(tmp_path, [[0.5, 0.5]], [1], [1])
    assert result["validation"]["exact_tie_mismatches"] == 1
    assert result["metrics"]["accuracy"]["value"] == 0
    assert result["legacy_policy_checks"]["saved_label_accuracy"] == 1


def test_roundtrip_parser_keeps_near_tie_order(tmp_path: Path) -> None:
    p = np.nextafter(0.5, 1)
    result = calculate(tmp_path, [[0.5, p]], [1], [1])
    assert result["validation"]["saved_prediction_mismatches"] == 0
    assert result["metrics"]["accuracy"]["value"] == 1


def test_chunk_size_and_score_memory_map_do_not_change_results(tmp_path: Path) -> None:
    probabilities = [[0.8, 0.2], [0.6, 0.4], [0.1, 0.9]]
    first = calculate(tmp_path, probabilities, [0, 1, 1], chunk_rows=1, memory_bytes=1)
    second = calculate(tmp_path, probabilities, [0, 1, 1])
    assert first["metrics"] == second["metrics"]
    assert not list(tmp_path.glob("step4_scores_*"))


@pytest.mark.parametrize("probabilities,reason", [
    ([[1.1, -0.1]], "outside_unit_interval"), ([[0.2, 0.2]], "row_sums_invalid"),
    ([[float("nan"), 1]], "nonfinite_probabilities"),
])
def test_invalid_probabilities_block_computation(tmp_path: Path, probabilities: list[list[float]], reason: str) -> None:
    with pytest.raises(PredictionFailure, match=reason):
        calculate(tmp_path, probabilities, [0], [0])


def test_explicit_sample_ids_are_verified_without_label_only_assumption(tmp_path: Path) -> None:
    result = calculate(tmp_path, [[0.8, 0.2], [0.2, 0.8]], [0, 1], row_ids=["0", "1"])
    assert result["validation"]["sample_identity_verified"] is True
    with pytest.raises(PredictionFailure, match="sample_ids_order"):
        calculate(tmp_path, [[0.8, 0.2], [0.2, 0.8]], [0, 1], row_ids=["1", "0"])


def test_zero_probability_nll_uses_locked_floor_and_brier_is_unscaled(tmp_path: Path) -> None:
    result = calculate(tmp_path, [[0, 1]], [0])
    assert result["metrics"]["nll"]["value"] == pytest.approx(-np.log(1e-15))
    assert result["metrics"]["brier_score"]["value"] == 2


def test_ece_bin_boundaries_are_right_closed(tmp_path: Path) -> None:
    result = calculate(tmp_path, [[0.5, 0.5], [0.6, 0.4], [1, 0]], [0, 0, 0])
    counts = {row["bin_index"]: row["count"] for row in result["calibration"] if row["bins"] == 10}
    assert counts[4] == counts[5] == counts[9] == 1



def test_saved_targets_must_match_order_not_just_class_counts(tmp_path: Path) -> None:
    raw = b'y_true,y_pred,prob_class_0,prob_class_1\n1,1,0.2,0.8\n0,0,0.8,0.2\n'
    with pytest.raises(PredictionFailure, match="targets_order_mismatch"):
        calculate_predictions(io.BytesIO(raw), ["0", "1"], np.array([0, 1]), ["0", "1"], metric_definitions(), tmp_path)
