"""Locked dataset-unit statistical methods; no training or observational promotion."""

from __future__ import annotations

import hashlib
import itertools
import json
import math
import warnings
from typing import Any

import numpy as np
from scipy import stats


def vector(values: Any) -> np.ndarray:
    result = np.asarray(values, dtype=np.float64)
    if result.ndim != 1 or not np.isfinite(result).all():
        raise ValueError("Statistical inputs must be finite 1-D values; no silent row removal")
    return result


def derived_seed(protocol_fingerprint: str, test_id: str, purpose: str) -> int:
    encoded = json.dumps([protocol_fingerprint, test_id, purpose], separators=(",", ":"))
    return int.from_bytes(hashlib.sha256(encoded.encode()).digest()[:8], "big")


def rng_record(rng: np.random.Generator) -> str:
    return json.dumps(rng.bit_generator.state, sort_keys=True, separators=(",", ":"))


def unavailable(reason: str, **details: Any) -> dict[str, Any]:
    return {"status": "unavailable", "reason": reason, **details}


def safe_p(value: float) -> dict[str, Any]:
    if not math.isfinite(value) or not 0 <= value <= 1:
        raise ValueError("A p-value must be finite and in [0,1]")
    if value == 0:
        return {"p_value": None, "p_upper_bound": float(np.nextafter(0., 1.)), "p_underflow": True,
                "p_display": "<4.9406564584124654e-324"}
    return {"p_value": float(value), "p_upper_bound": None, "p_underflow": False, "p_display": repr(float(value))}


def quantized(values: Any, decimals: int = 12, tolerance: float = 1e-12) -> np.ndarray:
    result = np.round(vector(values), decimals)
    result[np.abs(result) <= tolerance] = 0.
    return result


def effect_summary(values: Any, decimals: int = 12, tolerance: float = 1e-12) -> dict[str, Any]:
    """Summarize paired per-unit effects: n, mean/median, SD/SE, rank-biserial correlation, Cohen dz, and improvement/harm/tie counts."""
    x = vector(values)
    q = quantized(x, decimals, tolerance)
    nonzero = q[q != 0]
    ranks = stats.rankdata(np.abs(nonzero)) if len(nonzero) else np.array([])
    sd = float(x.std(ddof=1)) if len(x) >= 2 else None
    return {"n_units": len(x), "mean_effect": float(x.mean()) if len(x) else None,
            "median_effect": float(np.median(x)) if len(x) else None, "dataset_sd": sd,
            "dataset_se": sd / math.sqrt(len(x)) if sd is not None else None,
            "rank_biserial": float(np.dot(np.sign(nonzero), ranks) / ranks.sum()) if len(ranks) else None,
            "cohens_dz": float(x.mean() / sd) if sd is not None and sd > 0 else None,
            "improvements": int(np.sum(q > 0)), "harms": int(np.sum(q < 0)), "ties": int(np.sum(q == 0)),
            "zero_policy": "round_once_then_abs_le_tolerance; estimates_and_bootstrap_unrounded",
            "standardization_status": "defined" if sd is not None and sd > 0 else "undefined_insufficient_or_constant_variance"}


def mean_interval(values: Any, seed: int, resamples: int = 10000, confidence: float = .95) -> dict[str, Any]:
    """BCa bootstrap interval for the mean of independent units (percentile fallback if BCa is unstable). Returns an unavailable-status dict below two units; raises ValueError for invalid confidence/resamples."""
    x = vector(values)
    if len(x) < 2:
        return unavailable("fewer_than_two_independent_units", lower=None, upper=None, n_units=len(x))
    if not 0 < confidence < 1 or resamples < 1:
        raise ValueError("Invalid bootstrap settings")
    rng = np.random.default_rng(seed)
    before = rng_record(rng)
    flags = []
    if np.all(x == x[0]):
        lower, upper, method, performed = float(x[0]), float(x[0]), "constant_panel_point_interval", 0
        flags.append("constant_observed_panel_does_not_establish_zero_population_uncertainty")
    else:
        batch = max(1, min(512, (32 * 1024 * 1024) // (8 * len(x))))
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", stats.DegenerateDataWarning)
            result = stats.bootstrap((x,), np.mean, paired=True, vectorized=True, batch=batch,
                                     n_resamples=resamples, confidence_level=confidence, method="BCa", rng=rng)
        flags.extend(str(warning.message) for warning in caught)
        lower, upper = float(result.confidence_interval.low), float(result.confidence_interval.high)
        method, performed = "BCa_paired_unit_mean", resamples
        if not math.isfinite(lower) or not math.isfinite(upper):
            distribution = result.bootstrap_distribution
            if not np.isfinite(distribution).all():
                raise ValueError("Bootstrap distribution contains nonfinite values")
            lower, upper = map(float, np.quantile(distribution, [(1 - confidence) / 2, (1 + confidence) / 2]))
            method = "percentile_fallback_same_bootstrap_draws"
            flags.append("BCa_unstable_percentile_fallback")
        if lower == upper:
            flags.append("point_interval_limited_to_observed_panel")
    return {"status": "computed", "reason": "", "lower": lower, "upper": upper, "method": method,
            "confidence_level": confidence, "coverage": "pointwise; not simultaneous", "n_units": len(x),
            "resamples_requested": resamples, "resamples_performed": performed, "rng_seed": seed,
            "rng_algorithm": "PCG64", "rng_state_before": before, "rng_state_after": rng_record(rng), "warnings": flags}


def monte_carlo(extreme: int, resamples: int) -> dict[str, Any]:
    if not 0 <= extreme <= resamples or resamples < 1:
        raise ValueError("Invalid Monte Carlo counts")
    p = (extreme + 1) / (resamples + 1)
    interval = stats.binomtest(extreme, resamples).proportion_ci(confidence_level=.95, method="exact")
    return {**safe_p(p), "extreme_count": extreme, "resamples": resamples,
            "p_resolution": 1 / (resamples + 1), "mc_standard_error": math.sqrt(p * (1 - p) / (resamples + 1)),
            "mc_interval_lower": float(interval.low), "mc_interval_upper": float(interval.high),
            "mc_interval_scope": "95% exact binomial interval for MC tail probability; not an effect CI"}


def sign_randomization(weights: np.ndarray, observed: float, seed: int, resamples: int, exact: bool) -> dict[str, Any]:
    n = len(weights)
    rng = np.random.default_rng(seed)
    before = rng_record(rng)
    total = 2 ** n if exact else resamples
    extreme = 0
    threshold = max(0., observed - 100 * np.finfo(float).eps * max(observed, float(np.abs(weights).sum())))
    for start in range(0, total, 512):
        size = min(512, total - start)
        if exact:
            signs = 2 * ((np.arange(start, start + size, dtype=np.uint64)[:, None] >> np.arange(n, dtype=np.uint64)) & 1).astype(float) - 1
        else:
            signs = 2 * rng.integers(0, 2, size=(size, n), dtype=np.int8) - 1
        extreme += int(np.sum(np.abs(signs @ weights) >= threshold))
    result = {**safe_p(extreme / total), "extreme_count": extreme, "resamples": total, "p_resolution": 1 / total,
              "mc_standard_error": None, "mc_interval_lower": None, "mc_interval_upper": None} if exact else monte_carlo(extreme, total)
    return {**result, "rng_seed": seed, "rng_algorithm": "PCG64", "rng_state_before": before, "rng_state_after": rng_record(rng)}


def signed_rank(values: Any, seed: int, resamples: int = 100000, decimals: int = 12, tolerance: float = 1e-12) -> dict[str, Any]:
    """Wilcoxon signed-rank test on paired effects; exact where feasible, otherwise seeded Monte Carlo."""
    raw = vector(values)
    if len(raw) < 2:
        return unavailable("fewer_than_two_independent_units", statistic=None, p_value=None)
    q = quantized(raw, decimals, tolerance)
    x = q[q != 0]
    zeros = len(raw) - len(x)
    if not len(x):
        return {"status": "computed", "reason": "all_zero_conservative_convention", "statistic": 0., **safe_p(1.),
                "method": "all_zero_conservative", "n_nonzero": 0, "zero_count": zeros, "tied_absolute_ranks": False}
    ranks = stats.rankdata(np.abs(x))
    tied = len(np.unique(np.abs(x))) < len(x)
    statistic = float(min(ranks[x > 0].sum(), ranks[x < 0].sum()))
    if not tied and not zeros and len(x) <= 50:
        result = {**safe_p(float(stats.wilcoxon(x, alternative="two-sided", zero_method="wilcox", method="exact").pvalue)),
                  "method": "exact_signed_rank_distribution", "p_resolution": 2 / (2 ** len(x)), "resamples": None}
    else:
        exact = len(x) <= 20
        result = {**sign_randomization(ranks, abs(float(np.dot(np.sign(x), ranks))), seed, resamples, exact),
                  "method": "exact_signed_rank_sign_flips" if exact else "monte_carlo_signed_rank_sign_flips"}
    return {"status": "computed", "reason": "", "statistic": statistic, "n_nonzero": len(x), "zero_count": zeros,
            "tied_absolute_ranks": tied, **result}


def sign_flip_mean(values: Any, seed: int, resamples: int = 100000) -> dict[str, Any]:
    """Sign-flip randomization test for the mean paired effect."""
    raw = vector(values)
    if len(raw) < 2:
        return unavailable("fewer_than_two_independent_units", statistic=None, p_value=None)
    x = raw[raw != 0]
    if not len(x):
        return {"status": "computed", "reason": "all_zero_conservative_convention", "statistic": 0., **safe_p(1.),
                "method": "all_zero_conservative", "n_nonzero": 0}
    exact = len(x) <= 20
    return {"status": "computed", "reason": "", "statistic": float(raw.mean()), "n_nonzero": len(x),
            **sign_randomization(x, abs(float(x.sum())), seed, resamples, exact),
            "method": "exact_mean_sign_flips" if exact else "monte_carlo_mean_sign_flips",
            "numeric_policy": "unrounded mean estimand; exact zeros removed from sign enumeration only"}


def spearman_permutation(covariates: Any, effects: Any, seed: int, resamples: int = 100000) -> dict[str, Any]:
    """Permutation test for the Spearman correlation between covariates and effects."""
    x, y = vector(covariates), vector(effects)
    if len(x) != len(y):
        raise ValueError("Covariate/effect rows must align")
    if len(x) < 2:
        return unavailable("fewer_than_two_independent_families", statistic=None, p_value=None)
    rx, ry = stats.rankdata(x), stats.rankdata(y)
    rx, ry = rx - rx.mean(), ry - ry.mean()
    denominator = float(np.linalg.norm(rx) * np.linalg.norm(ry))
    if denominator == 0:
        return unavailable("constant_covariate_or_effect", statistic=None, p_value=None)
    rho = float(np.clip(np.dot(rx, ry) / denominator, -1, 1))
    total_assignments = math.factorial(len(x))
    exact = total_assignments <= 1000000
    total = total_assignments if exact else resamples
    rng = np.random.default_rng(seed)
    before = rng_record(rng)
    iterator = itertools.permutations(ry) if exact else None
    extreme = 0
    threshold = max(0., abs(rho) - 100 * np.finfo(float).eps)
    for start in range(0, total, 512):
        size = min(512, total - start)
        permutations = np.asarray(list(itertools.islice(iterator, size))) if iterator is not None else rng.permuted(np.broadcast_to(ry, (size, len(y))), axis=1)
        extreme += int(np.sum(np.abs(permutations @ rx / denominator) >= threshold))
    result = {**safe_p(extreme / total), "resamples": total, "extreme_count": extreme, "p_resolution": 1 / total} if exact else monte_carlo(extreme, total)
    return {"status": "computed", "reason": "", "statistic": rho, **result,
            "method": "exact_family_label_permutations" if exact else "monte_carlo_family_label_permutations",
            "rng_seed": seed, "rng_state_before": before, "rng_state_after": rng_record(rng), "rng_algorithm": "PCG64"}


def friedman_permutation(values: Any, seed: int, resamples: int = 100000, minimum_datasets: int = 10, decimals: int = 12) -> dict[str, Any]:
    """Permutation Friedman test across matched datasets for three or more methods."""
    scores = np.asarray(values, dtype=float)
    if scores.ndim != 2 or not np.isfinite(scores).all():
        raise ValueError("Friedman requires a finite complete dataset-by-method matrix")
    n, k = scores.shape
    if n < minimum_datasets or k < 3:
        return unavailable("friedman_requires_at_least_three_methods_and_minimum_dataset_panel", statistic=None, p_value=None, n_methods=k)
    rounded = np.round(scores, decimals)
    ranks = stats.rankdata(rounded, axis=1)
    tie_sum = sum(sum(int(c) ** 3 - int(c) for c in np.unique(row, return_counts=True)[1]) for row in rounded)
    correction = 1 - tie_sum / (n * (k ** 3 - k))
    if correction == 0:
        return {"status": "computed", "reason": "all_methods_tied", "statistic": 0., **safe_p(1.), "method": "all_methods_tied_conservative", "n_methods": k}

    def statistic(sums: np.ndarray) -> np.ndarray:
        return (12 / (n * k * (k + 1)) * np.square(sums).sum(axis=-1) - 3 * n * (k + 1)) / correction

    observed = max(0., float(statistic(ranks.sum(axis=0))))
    assignments = math.factorial(k) ** n
    exact = assignments <= 1000000
    total = assignments if exact else resamples
    rng = np.random.default_rng(seed)
    before = rng_record(rng)
    iterator = itertools.product(tuple(itertools.permutations(range(k))), repeat=n) if exact else None
    extreme = 0
    batch = max(1, min(128, (32 * 1024 * 1024) // (8 * n * k)))
    for start in range(0, total, batch):
        size = min(batch, total - start)
        source = np.broadcast_to(ranks, (size, n, k))
        if iterator is not None:
            indices = np.asarray(list(itertools.islice(iterator, size)))
            shuffled = np.take_along_axis(source, indices, axis=2)
        else:
            shuffled = rng.permuted(source, axis=2)
        simulated = statistic(shuffled.sum(axis=1))
        extreme += int(np.sum(simulated >= observed - 100 * np.finfo(float).eps * max(1., observed)))
    result = {**safe_p(extreme / total), "resamples": total, "extreme_count": extreme, "p_resolution": 1 / total} if exact else monte_carlo(extreme, total)
    return {"status": "computed", "reason": "", "statistic": observed, "n_methods": k, "tie_correction": correction, **result,
            "method": "exact_within_dataset_method_permutations" if exact else "monte_carlo_within_dataset_method_permutations",
            "rng_seed": seed, "rng_algorithm": "PCG64", "rng_state_before": before, "rng_state_after": rng_record(rng)}


def mcnemar_exact(first: Any, second: Any) -> dict[str, Any]:
    """Exact McNemar test on aligned binary improvement indicators; raises ValueError on misaligned or non-binary input."""
    a, b = vector(first), vector(second)
    if len(a) != len(b) or not np.isin(a, [0, 1]).all() or not np.isin(b, [0, 1]).all():
        raise ValueError("McNemar requires aligned binary dataset improvement indicators")
    if len(a) < 2:
        return unavailable("fewer_than_two_independent_datasets", statistic=None, p_value=None)
    first_only, second_only = int(np.sum((a == 1) & (b == 0))), int(np.sum((a == 0) & (b == 1)))
    discordant = first_only + second_only
    p = float(stats.binomtest(first_only, discordant, p=.5).pvalue) if discordant else 1.
    return {"status": "computed", "reason": "no_discordance_conservative_convention" if not discordant else "",
            "statistic": min(first_only, second_only), **safe_p(p), "method": "exact_discordant_binomial",
            "first_only": first_only, "second_only": second_only, "discordant": discordant,
            "improvement_proportion_difference": float(np.mean(a - b))}


def adjust_pvalues(values: list[float | None], method: str) -> list[float | None]:
    """Use unavailable p=1 internally over the FULL planned family; mask on export."""
    p = np.array([1. if value is None else value for value in values], dtype=float)
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)):
        raise ValueError("Invalid multiplicity inputs")
    if not len(p):
        return []
    order = np.argsort(p, kind="stable")
    ranked, m = p[order], len(p)
    if method.casefold() == "holm":
        adjusted = np.maximum.accumulate((m - np.arange(m)) * ranked)
    elif method.casefold() == "by":
        adjusted = np.minimum.accumulate((ranked * m * np.sum(1 / np.arange(1, m + 1)) / np.arange(1, m + 1))[::-1])[::-1]
    else:
        raise ValueError("Only locked Holm/BY corrections are supported")
    restored = np.empty(m)
    restored[order] = np.minimum(adjusted, 1)
    return [None if value is None else float(restored[i]) for i, value in enumerate(values)]
