# Research Software Toolkit

Experimental research code by Yoav Gvili, released for public use as-is.
This repository collects four small, independent Python packages extracted
from larger research projects. Each package lives in `packages/`, has its own
`pyproject.toml`, README, and tests, and can be installed on its own —
installing one does not pull in the others' dependencies.

| Package | What it does |
| --- | --- |
| [ml-evaluation-toolkit](packages/ml-evaluation-toolkit/) | Audit saved classification predictions and compare matched experiments reproducibly |
| [windows-cpu-topology](packages/windows-cpu-topology/) | Read Windows CPU sets and pick distinct high-performance (P) cores |
| [tle-dataset-toolkit](packages/tle-dataset-toolkit/) | Split TLE forecasting datasets by satellite; select causal targets |
| [quantum-circuit-toolkit](packages/quantum-circuit-toolkit/) | Generate seeded OpenQASM 3 circuits from a named gate database |

Install any package from its directory, for example:

```sh
cd packages/windows-cpu-topology
python -m pip install .
```

Python 3.12 or later is required. See each package's README for its
dependencies, examples, modules, and limitations. Deliberately not included:
datasets, trained models, experiment runners, and project-specific
orchestration from the original research projects. Where a mature library
already does the job (scikit-learn metrics, Qiskit execution, SGP4
propagation), these packages build on it or stay out of the way — check each
README's limitations section.

## For AI tools

[`AGENTS.md`](AGENTS.md) holds agent/contributor rules (package boundaries,
domain guardrails, install/test commands) and [`llms.txt`](llms.txt) is a
compact machine-readable index of each package's entry points.

## License and support

Copyright (c) 2025-2026 Yoav Gvili. Released under the [MIT License](LICENSE);
each package directory contains its own copy of the license.

This is an experimental research-code release, provided **AS IS**, without
warranty of any kind and without liability to the extent permitted by the MIT
License. No technical support, maintenance, updates, bug fixes, or security
fixes are provided, now or in the future, and no response to issues or pull
requests is promised. Users are responsible for validating the code and any
results for their intended use.
