"""Edge cases for statistics and exact-matching helpers."""
import pytest

from ml_evaluation_toolkit.exact_matching import semantic_key, unique_index
from ml_evaluation_toolkit.prediction_metrics import metric_discrepancies
from ml_evaluation_toolkit.research_statistics import (
    adjust_pvalues,
    effect_summary,
    mean_interval,
    mcnemar_exact,
)


def test_effect_summary_of_no_units():
    summary = effect_summary([])
    assert summary["n_units"] == 0
    assert summary["mean_effect"] is None
    assert summary["standardization_status"] == "undefined_insufficient_or_constant_variance"


def test_mean_interval_needs_two_units():
    result = mean_interval([1.0], seed=1)
    assert result["status"] == "unavailable"
    assert result["reason"] == "fewer_than_two_independent_units"


def test_adjust_pvalues_holm_passes_unavailable_through():
    assert adjust_pvalues([0.01, None, 0.04], "holm") == [0.03, None, 0.08]


def test_adjust_pvalues_rejects_unlocked_method():
    with pytest.raises(ValueError, match="Only locked Holm/BY"):
        adjust_pvalues([0.1], "bh")


def test_mcnemar_exact_balanced_discordance():
    result = mcnemar_exact([1, 0, 1, 0], [0, 0, 1, 1])
    assert result["status"] == "computed"
    assert result["p_value"] == 1.0
    assert result["discordant"] == 2


def test_mcnemar_exact_rejects_misaligned_input():
    with pytest.raises(ValueError, match="aligned binary"):
        mcnemar_exact([1, 0], [1])


def test_metric_discrepancies_reports_missing_metrics():
    discrepancies = metric_discrepancies({}, {})
    assert {row["metric"] for row in discrepancies} == {
        "accuracy", "balanced_accuracy", "macro_f1", "nll", "brier_score", "ece"}


def _entity(**overrides):
    entity = {name: "x" for name in (
        "dataset_id", "target_identity", "formulation", "class_mapping_sha256",
        "split_fingerprint", "test_indices_sha256", "test_targets_sha256", "model",
        "hyperparameters_json", "hyperparameters_status", "training_protocol_json",
        "training_protocol_status", "condition_id", "regularizer_id", "seed")}
    entity.update(overrides)
    return entity


def test_unique_index_rejects_duplicate_semantic_keys():
    with pytest.raises(ValueError, match="Many-to-many risk"):
        unique_index([_entity(), _entity()])


def test_semantic_key_requires_identity_fields():
    with pytest.raises(KeyError):
        semantic_key({"dataset_id": "only-this-one"})
