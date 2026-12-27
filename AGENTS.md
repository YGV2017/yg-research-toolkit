# AGENTS.md — guidance for AI assistants and contributors

Experimental research code by Yoav Gvili, released **as is** under MIT.
**No support, maintenance, updates, bug fixes, or security fixes are offered
now or in the future** (see the "License and support" section of every
README). Do not promise users fixes, timelines, or a response.

## Layout (one repo, four independent packages)

| Package dir | Import name | Purpose | Heavy deps |
| --- | --- | --- | --- |
| `packages/ml-evaluation-toolkit` | `ml_evaluation_toolkit` | Audit saved classification predictions; paired-experiment statistics | numpy, pandas, scipy, scikit-learn |
| `packages/windows-cpu-topology` | `windows_cpu_topology` | Windows CPU sets; select distinct P-cores | psutil |
| `packages/tle-dataset-toolkit` | `tle_dataset_toolkit` | TLE records: NORAD-group dataset split, causal horizon targets, checksums | torch, pandas, pydantic |
| `packages/quantum-circuit-toolkit` | `quantum_circuit_toolkit` | Seeded OpenQASM 3 generation from a JSON gate database; Qiskit validation | qiskit, qiskit-qasm3-import |

## Rules

- Packages are independent: **no cross-package imports**, no shared code.
  Duplication between packages is acceptable; coupling is not.
- Python ≥3.12. Each package has its own `pyproject.toml`, `LICENSE`,
  `README.md`, and `tests/`. Keep versions at `0.1.0` unless told otherwise.
- Never commit credentials, `.env` files, datasets, trained models, or
  experiment outputs. `.gitignore` covers these — don't weaken it.
- Keep README examples runnable; if you change a public API, update the
  README example and add a test in the same change.
- Domain guardrails (do not weaken in docs or code):
  - ML statistics assume independent matched units; the code cannot verify
    independence or comparability. Metrics reuse scikit-learn/SciPy
    conventions — don't silently change definitions (`metric_definitions`).
  - TLE split is by satellite id, **not** chronological. Targets must come
    from TLEs available at the forecast origin for causal claims.
  - Quantum validation is syntactic only (Qiskit parse). The generator's
    mid-circuit/flow/loop schema fields are not implemented.
  - CPU topology reads processor group 0 only and *refuses* (raises) on
    homogeneous systems instead of guessing P-cores.

## Install and test (per package)

```sh
python -m pip install ./packages/<package>[test]
cd packages/<package> && python -m pytest -q
```

`pyproject.toml` already sets `testpaths`/`pythonpath`, so running pytest
inside a package directory uses its `src/` tree directly. On Windows, torch
installs are large; for CI/local TLE tests prefer the CPU wheel:
`pip install torch --index-url https://download.pytorch.org/whl/cpu`.

## Machine-readable index

See `llms.txt` in the repo root for a compact, AI-oriented map of entry
points per package.
