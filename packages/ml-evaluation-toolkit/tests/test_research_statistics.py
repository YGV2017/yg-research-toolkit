"""Hand-calculated statistical cases and SciPy reference checks."""

from __future__ import annotations

import math
from types import SimpleNamespace

import numpy as np
import pytest
from scipy import stats

from ml_evaluation_toolkit.research_statistics import (
    adjust_pvalues,
    derived_seed,
    effect_summary,
    friedman_permutation,
    mcnemar_exact,
    mean_interval,
    monte_carlo,
    safe_p,
    sign_flip_mean,
    signed_rank,
    spearman_permutation,
)


def test_five_nonzero_sign_pairs_have_coarse_exact_resolution() -> None:
    result = sign_flip_mean([1, 2, 3, 4, 5], seed=1)
    assert result["p_value"] == .0625 and result["resamples"] == 32
    assert result["statistic"] == 3
    assert result["method"] == "exact_mean_sign_flips"
    rank = signed_rank([1, 2, 3, 4, 5], seed=1)
    assert rank["p_value"] == .0625 and rank["statistic"] == 0


def test_signed_rank_ties_and_zeros_use_exact_sign_randomization() -> None:
    result = signed_rank([0, 1, 1, 2], seed=2)
    assert result["method"] == "exact_signed_rank_sign_flips"
    assert result["p_value"] == .25 and result["n_nonzero"] == 3 and result["zero_count"] == 1
    assert result["tied_absolute_ranks"]


@pytest.mark.parametrize("function", [signed_rank, sign_flip_mean])
def test_zero_and_singleton_panels_have_explicit_policies(function) -> None:
    zero = function([0, 0, 0], seed=1)
    assert zero["p_value"] == 1 and zero["statistic"] == 0
    assert function([1], seed=1)["status"] == "unavailable"


def test_mc_p_never_zero_and_uncertainty_is_recorded() -> None:
    result = monte_carlo(0, 99)
    assert result["p_value"] == .01 and result["p_resolution"] == .01
    assert result["mc_standard_error"] > 0 and result["mc_interval_upper"] > 0
    first = sign_flip_mean(np.arange(1, 23), seed=1234, resamples=199)
    assert first == sign_flip_mean(np.arange(1, 23), seed=1234, resamples=199)
    assert first["method"] == "monte_carlo_mean_sign_flips" and first["p_value"] >= 1 / 200


def test_bootstrap_is_deterministic_and_preserves_paired_difference_units() -> None:
    differences = np.array([.1, .2, .4, .8])
    first = mean_interval(differences, seed=42, resamples=1000)
    assert first == mean_interval(differences, seed=42, resamples=1000)
    reference = stats.bootstrap((differences,), np.mean, paired=True, vectorized=True, batch=512,
                                n_resamples=1000, confidence_level=.95, method="BCa", rng=np.random.default_rng(42))
    assert first["lower"] == reference.confidence_interval.low and first["upper"] == reference.confidence_interval.high
    # Exactly represented fractions avoid reordering floating-point ties in BCa's bias count.
    exact = np.array([.125, .25, .5, 1.])
    origin = mean_interval(exact, seed=42, resamples=1000)
    shifted = mean_interval(exact + .5, seed=42, resamples=1000)
    assert shifted["lower"] == pytest.approx(origin["lower"] + .5)
    assert shifted["upper"] == pytest.approx(origin["upper"] + .5)


def test_constant_ci_is_flagged_and_not_population_certainty() -> None:
    result = mean_interval([.2, .2, .2], seed=1)
    assert result["lower"] == result["upper"] == .2 and result["resamples_performed"] == 0
    assert result["warnings"]
    assert mean_interval([.2], seed=1)["status"] == "unavailable"


def test_unstable_bca_falls_back_to_same_bootstrap_draws(monkeypatch) -> None:
    calls = []

    def unstable(*args, **kwargs):
        calls.append(kwargs)
        return SimpleNamespace(confidence_interval=SimpleNamespace(low=math.nan, high=math.nan),
                               bootstrap_distribution=np.array([-1., 0., 1.]))

    monkeypatch.setattr(stats, "bootstrap", unstable)
    result = mean_interval([1., 2., 4.], seed=1, resamples=1000)
    assert len(calls) == 1 and result["method"] == "percentile_fallback_same_bootstrap_draws"
    assert result["lower"] == pytest.approx(-.95) and result["upper"] == pytest.approx(.95)


def test_rank_effects_variance_and_raw_estimates_are_distinct() -> None:
    result = effect_summary([1, 2, 3])
    assert result["mean_effect"] == 2 and result["dataset_sd"] == 1 and result["cohens_dz"] == 2
    assert result["dataset_se"] == pytest.approx(1 / math.sqrt(3)) and result["rank_biserial"] == 1
    constant = effect_summary([1, 1, 1])
    assert constant["cohens_dz"] is None and constant["dataset_sd"] == 0
    tiny = effect_summary([1e-13, 2e-13])
    assert tiny["mean_effect"] > 0 and tiny["ties"] == 2 and tiny["rank_biserial"] is None
    assert signed_rank([1e-13] * 5, seed=1)["p_value"] == 1
    assert sign_flip_mean([1e-13] * 5, seed=1)["p_value"] == .0625


def test_family_corrections_include_unavailable_planned_slots() -> None:
    assert adjust_pvalues([.01, .04, .03], "Holm") == pytest.approx([.03, .06, .06])
    corrected = adjust_pvalues([.01, None, .04], "Holm")
    assert corrected[0] == .03 and corrected[1] is None and corrected[2] == .08
    values = [.01, .04, .03, .8]
    assert adjust_pvalues(values, "BY") == pytest.approx(stats.false_discovery_control(values, method="by"))
    assert adjust_pvalues([None, None], "Holm") == [None, None]


def test_underflow_is_reported_as_bound_and_invalid_p_values_rejected() -> None:
    value = safe_p(0.)
    assert value["p_value"] is None and value["p_upper_bound"] > 0 and value["p_underflow"]
    with pytest.raises(ValueError):
        safe_p(-.01)
    with pytest.raises(ValueError):
        adjust_pvalues([float("nan")], "Holm")


def test_spearman_uses_exact_label_permutations_and_handles_constants() -> None:
    result = spearman_permutation([1, 2, 3], [2, 4, 6], seed=1)
    assert result["statistic"] == pytest.approx(1) and result["p_value"] == pytest.approx(1 / 3)
    assert result["resamples"] == 6 and result["method"] == "exact_family_label_permutations"
    inverse = spearman_permutation([1, 2, 3], [6, 4, 2], seed=1)
    assert inverse["statistic"] == pytest.approx(-1) and inverse["p_value"] == result["p_value"]
    assert spearman_permutation([1, 1], [2, 3], seed=1)["status"] == "unavailable"


def test_friedman_exact_tie_correction_and_minimum_panel() -> None:
    matrix = np.array([[1., 2., 3.], [1., 2., 3.]])
    result = friedman_permutation(matrix, seed=1, minimum_datasets=2)
    assert result["statistic"] == pytest.approx(4) and result["p_value"] == pytest.approx(1 / 6)
    assert result["resamples"] == 36
    assert friedman_permutation(matrix, seed=1)["status"] == "unavailable"
    ties = friedman_permutation(np.ones((10, 3)), seed=1)
    assert ties["p_value"] == 1 and ties["statistic"] == 0
    tied_matrix = np.array([[1., 1., 3.], [2., 2., 4.]])
    actual = friedman_permutation(tied_matrix, seed=1, minimum_datasets=2)
    assert actual["statistic"] == pytest.approx(stats.friedmanchisquare(*tied_matrix.T).statistic)


def test_friedman_mc_and_covariate_mc_are_reproducible() -> None:
    matrix = np.tile([1., 2., 3.], (10, 1))
    first = friedman_permutation(matrix, seed=99, resamples=99)
    assert first == friedman_permutation(matrix, seed=99, resamples=99) and first["p_value"] > 0
    cov = spearman_permutation(np.arange(10), np.arange(10), seed=77, resamples=99)
    assert cov == spearman_permutation(np.arange(10), np.arange(10), seed=77, resamples=99) and cov["p_value"] > 0


def test_mcnemar_is_on_dataset_indicators_and_exact_discordance() -> None:
    result = mcnemar_exact([1] * 5, [0] * 5)
    assert result["p_value"] == .0625 and result["discordant"] == 5
    assert result["improvement_proportion_difference"] == 1
    assert mcnemar_exact([1, 0], [1, 0])["p_value"] == 1
    assert mcnemar_exact([1], [0])["status"] == "unavailable"


@pytest.mark.parametrize("values", [[1., float("nan")], [1., float("inf")], [[1, 2]]])
def test_invalid_inputs_are_never_silently_dropped(values) -> None:
    with pytest.raises(ValueError):
        effect_summary(values)


def test_rng_seeds_bind_protocol_test_and_purpose() -> None:
    value = derived_seed("protocol-A", "test-A", "bootstrap")
    assert value == derived_seed("protocol-A", "test-A", "bootstrap") and 0 <= value < 2 ** 64
    assert len({value, derived_seed("protocol-B", "test-A", "bootstrap"), derived_seed("protocol-A", "test-B", "bootstrap"),
                derived_seed("protocol-A", "test-A", "permutation")}) == 4
