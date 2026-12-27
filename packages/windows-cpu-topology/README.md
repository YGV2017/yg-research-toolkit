# Windows CPU Topology

A small Python utility by Yoav Gvili for querying Windows CPU sets and selecting
logical processors on distinct performance cores for parallel compute workloads.

## Features

- Parse variable-length Windows CPU-set records.
- Identify the highest efficiency class reported by Windows, which represents
  higher-performance processors on systems that expose heterogeneous core classes.
- Respect process affinity and CPU sets reserved for other processes.
- Select one logical CPU per distinct physical performance core, preferring
  unparked logical CPUs.

## Installation

Python 3.12 or later. Live topology discovery requires Windows.

```sh
python -m pip install .
```

## Example

```python
from windows_cpu_topology import windows_topology

topology = windows_topology(workers=4)
for slot in topology["slots"]:
    print(slot["logical_cpu"], slot["physical_core"])
```

The helper returns topology and selected logical CPU identifiers. Callers can use
those identifiers when configuring worker-process affinity.

## Limitations

The calculation assumes Windows reports distinct efficiency classes and selects
from processor group 0. It deliberately raises an error if the system does not
expose heterogeneous processor classes or if there are insufficient eligible
cores. Systems with multiple processor groups require additional review. The
parser and selection logic can be tested with synthetic CPU-set records on other
platforms.

## Tests

```sh
python -m pip install ".[test]"
python -m pytest -q
```


## License and support

Copyright (c) 2025-2026 Yoav Gvili. Released under the [MIT License](LICENSE).

This is an experimental research-code release, provided **AS IS**, without
warranty of any kind and without liability to the extent permitted by the MIT
License. No technical support, maintenance, updates, bug fixes, or security
fixes are provided, now or in the future, and no response to issues or pull
requests is promised. Users are responsible for validating the code and any
results for their intended use.
