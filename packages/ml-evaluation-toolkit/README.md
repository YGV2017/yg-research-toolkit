# ML Evaluation Toolkit

Research utilities for auditing single-label classification predictions, evaluating
probability quality, and comparing matched experiments. Authored by Yoav Gvili.

## Features

- Stream prediction CSV files and validate class columns, target order, sample IDs,
  probability bounds, row sums, and saved prediction consistency.
- Compute accuracy, balanced accuracy, full-label-universe macro F1, precision,
  recall, negative log-likelihood, multiclass Brier score, ECE, ROC AUC, and average
  precision where applicable. The returned results include metric statuses and
  validation details.
- Use a temporary memory map for score storage when the configured memory budget
  is exceeded. Metric algorithms can still require additional working memory.
- Compute paired effect summaries, bootstrap intervals, signed-rank and sign-flip
  tests, permutation-based Spearman and Friedman tests, exact McNemar tests, and
  Holm or Benjamini-Yekutieli multiplicity adjustments.
- Deduplicate and compare run records with explicit configuration and sample
  identity checks; record completed experiment groups using a configuration
  fingerprint and an atomic progress cache.

## Installation

Python 3.12 or later.

```sh
python -m pip install .
```

## Example

The prediction CSV uses integer encoded `y_true` and `y_pred` columns, one
`prob_class_N` column for each class, and an optional `row_index` column. Supply
the expected labels and sample identifiers from the evaluation split in its saved
order.

```python
from io import BytesIO
from pathlib import Path

import numpy as np

from ml_evaluation_toolkit import calculate_predictions, metric_definitions

csv = BytesIO(b"y_true,y_pred,prob_class_0,prob_class_1,row_index\n"
              b"0,0,0.8,0.2,row-a\n1,1,0.2,0.8,row-b\n")
report = calculate_predictions(
    csv, ["negative", "positive"], np.array([0, 1]),
    ["row-a", "row-b"], metric_definitions(), Path("output/scratch"),
)
print(report["metrics"]["accuracy"])
```

Independent, matched units can be supplied to the statistical module:

```python
from ml_evaluation_toolkit.research_statistics import mean_interval, sign_flip_mean

effects = [0.01, -0.02, 0.03, 0.04, 0.01]
print(mean_interval(effects, seed=42))
print(sign_flip_mean(effects, seed=42))
```

## Modules and limitations

| Module | Purpose |
| --- | --- |
| `prediction_metrics` | CSV validation, metrics and discrepancy reporting |
| `metric_definitions` | Explicit mathematical conventions and default policies |
| `research_statistics` | Deterministic statistical primitives and multiplicity correction |
| `exact_matching` | Schema-specific run identity, deduplication and paired comparisons |
| `experiment_progress` | Local persistent completion cache keyed by experiment fingerprints |

The statistical functions require scientifically appropriate independent units
and an appropriate analysis design. They cannot establish independence or
comparability on their own. ECE uses fixed equal-width bins, with additional
15- and 20-bin results. The Brier score is the unscaled sum across classes.
The run-record helpers retain the original research record schema and may need an
adapter for other experiment systems. The cache is intended for single-writer use.

## Tests

```sh
python -m pip install ".[test]"
python -m pytest -q
```

The tests use synthetic prediction files and statistical examples.


## License and support

Copyright (c) 2025-2026 Yoav Gvili. Released under the [MIT License](LICENSE).

This is an experimental research-code release, provided **AS IS**, without
warranty of any kind and without liability to the extent permitted by the MIT
License. No technical support, maintenance, updates, bug fixes, or security
fixes are provided, now or in the future, and no response to issues or pull
requests is promised. Users are responsible for validating the code and any
results for their intended use.
