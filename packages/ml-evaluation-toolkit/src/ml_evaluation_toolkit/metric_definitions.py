"""Versioned metric definitions and calculation policies."""

from __future__ import annotations

from typing import Any

SOURCES = [
    {"id": "demsar2006", "title": "Statistical Comparisons of Classifiers over Multiple Data Sets",
     "url": "https://www.jmlr.org/papers/v7/demsar06a.html"},
    {"id": "wilcoxon", "title": "SciPy 1.16.1 Wilcoxon: zeros, ties and roundoff",
     "url": "https://docs.scipy.org/doc/scipy-1.16.1/reference/generated/scipy.stats.wilcoxon.html"},
    {"id": "bootstrap", "title": "SciPy 1.16.1 bootstrap: paired BCa and degeneracy",
     "url": "https://docs.scipy.org/doc/scipy-1.16.1/reference/generated/scipy.stats.bootstrap.html"},
    {"id": "permutation", "title": "SciPy paired permutation tests",
     "url": "https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.permutation_test.html"},
    {"id": "multiplicity", "title": "statsmodels multiple-test corrections",
     "url": "https://www.statsmodels.org/stable/generated/statsmodels.stats.multitest.multipletests.html"},
    {"id": "f1", "title": "scikit-learn F1 averaging and label policy",
     "url": "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.f1_score.html"},
    {"id": "brier", "title": "scikit-learn Brier: conventions and multiclass scaling",
     "url": "https://scikit-learn.org/stable/modules/generated/sklearn.metrics.brier_score_loss.html"},
]


def metric_definitions() -> dict[str, Any]:
    """Explicit formulas avoid changing library-default definitions across versions."""
    main = {
        "accuracy": ("higher", "sum_i 1[y_i=argmax(p_i)] / N"),
        "balanced_accuracy": ("higher", "mean recall over classes present in y_true"),
        "macro_f1": ("higher", "mean_k 2 TP_k/(2 TP_k+FP_k+FN_k), over all saved K classes"),
        "nll": ("lower", "-mean_i log(max(p_i,y_i,1e-15)); natural logarithm; do not renormalize clipped values"),
        "brier_score": ("lower", "mean_i sum_k (p_ik - 1[y_i=k])^2; range [0,2], including binary"),
        "ece": ("lower", "sum_b (n_b/N)*abs(accuracy_b-mean_confidence_b); 10 equal-width bins"),
    }
    definitions = {name: {"tier": "main", "direction": direction, "definition": formula,
                          "applicability": "validated_single_label_classification"}
                   for name, (direction, formula) in main.items()}
    for metric in ("f1", "precision", "recall"):
        for averaging in ("macro", "weighted", "micro", "binary"):
            name = f"{averaging}_{metric}"
            if name == "macro_f1":
                continue
            definitions[name] = {
                "tier": "supplementary", "direction": "higher",
                "definition": f"{metric}: {averaging} averaging; TP/FP/FN from saved label universe",
                "applicability": "two_saved_classes" if averaging == "binary" else "validated_classification",
            }
        definitions[f"per_class_{metric}"] = {
            "tier": "descriptive", "direction": "higher", "definition": f"{metric} per original class with support",
            "applicability": "within_dataset_only; class indices have different meanings across datasets",
        }
    for name, formula, applicability in (
        ("binary_roc_auc", "ROC area using probability of saved class index 1", "two_test_classes_present"),
        ("binary_average_precision", "non-interpolated average precision using probability of class index 1", "two_test_classes_present"),
        ("macro_ovr_roc_auc", "unweighted mean one-versus-rest ROC AUC for K>2; all K classes must be present", "multiclass_all_classes_present"),
    ):
        definitions[name] = {"tier": "supplementary", "direction": "higher",
                             "definition": formula, "applicability": applicability}
    for bins in (15, 20):
        definitions[f"ece_{bins}"] = {"tier": "supplementary", "direction": "lower",
                                        "definition": f"ECE with {bins} equal-width bins; sensitivity to main ECE",
                                        "applicability": "validated_probability_rows"}
    definitions["observed_labels_macro_f1"] = {
        "tier": "descriptive", "direction": "higher", "definition": "Macro F1 over union(y_true,y_pred), preserving common legacy default behavior",
        "applicability": "legacy_policy_sensitivity_only; do not replace full-universe main F1",
    }
    for name, formula in (("training_seconds", "Saved measured training wall time"),
                          ("epochs_ran", "Saved executed epochs; descriptive effort, no preferred direction")):
        definitions[name] = {"tier": "descriptive", "direction": "lower" if name == "training_seconds" else "none",
                             "definition": formula, "applicability": "measured_and_hardware_protocol_comparable"}
    for name in ("mae", "rmse", "r_squared", "inference_seconds", "peak_memory"):
        definitions[name] = {"tier": "unavailable", "direction": "higher" if name == "r_squared" else "lower",
                             "definition": "Not reconstructed from categorical predictions or unmeasured resources",
                             "applicability": "requires_additional_original_measurement_or_approved_new_protocol"}
    return {
        "version": 1, "metrics": definitions, "main_endpoint": "macro_f1",
        "six_endpoint_family": list(main),
        "label_policy": {"universe": "All K classes in archived Stage 2 target_classes, in saved order",
                         "absent_true_class_f1": "zero contribution in main macro F1; export observed-label legacy variant separately",
                         "undefined_precision_recall": "zero_division=0 for metric convention; separately flag absent support/predictions",
                         "positive_class": "saved encoded index 1; report original label; not necessarily the clinically positive class",
                         "weights": "weighted metrics use test support; never pool class IDs across datasets",
                         "micro": "micro F1/precision/recall equal accuracy for single-label classification; not independent confirmation",
                         "balanced_accuracy": "present-test-class recall mean; save full-universe recall as macro_recall"},
        "class_primitives": {"precision": "TP/(TP+FP)", "recall": "TP/(TP+FN)",
                             "f1": "2TP/(2TP+FP+FN)", "support": "TP+FN", "confusion_matrix": "rows=true, columns=predicted, saved class order"},
        "probability_policy": {"bounds_tolerance": 0.0, "row_sum_absolute_tolerance": 1e-6,
                               "repair": "none; invalid probabilities block probability metrics; labels remain preserved",
                               "nll_floor": 1e-15, "brier_binary_rescale_by_half": False,
                               "argmax": "first saved class index on exact ties; retain original prediction separately",
                               "ece_bins": "[0,1/B], then (b/B,(b+1)/B]; empty bins have zero weight",
                               "ece_confidence": "max probability, correctness from the same argmax convention"},
        "statuses": ["computed", "undefined", "missing_input", "not_applicable", "not_measured", "validation_failed"],
        "comparability": "accuracy and F1 changes also shown in percentage points; Brier uses the same sum convention at every K",
    }
