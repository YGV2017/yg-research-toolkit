# Quantum Circuit Toolkit

Experimental OpenQASM 3 circuit generation utilities by Yoav Gvili. Provided
as released below; for running circuits, use Qiskit (Aer, IBM Runtime, …)
directly — this package generates and validates circuit text, it does not
execute anything.

## Features

- Pydantic configuration for seeded circuit generation.
- JSON gate/function database with 34 definitions across 23 files, including
  standard educational quantum algorithms (Bell/GHZ states, QFT, Grover,
  Deutsch–Jozsa, teleportation, …) and composite gates.
- Generate randomized layered circuits and per-function circuits, and write
  them as OpenQASM 3 files plus a configuration JSON.
- Parse and validate OpenQASM 3 files through Qiskit.

## Installation

Python 3.12 or later. Developed against Qiskit 2.x. From this directory:

```sh
python -m pip install .
```

## Example

```python
from importlib.resources import as_file, files

from quantum_circuit_toolkit import (
    ConfigQuantumCircuitGenerator,
    QuantumCircuitGeneratorV1,
    QuantumFunctionDB,
)

database = QuantumFunctionDB()
with as_file(files("quantum_circuit_toolkit").joinpath("gate_database")) as gate_dir:
    database.load_directory(str(gate_dir))

config = ConfigQuantumCircuitGenerator(
    seed=42, input_qubits=4, output_qubits=4, mid_outputs=0, depth=4,
    flow_control_chance=0.0, loop_chance=0.0, number_of_files_to_generate=10,
)
QuantumCircuitGeneratorV1(config, database).generate_circuits()
```

This writes QASM files and a configuration JSON to a timestamped output
directory.

## Limitations

The generator is an experimental V1 implementation. Its final measurement
expects equal input and output qubit counts. Mid-circuit measurement,
flow-control probability, and loop probability appear in the configuration
schema but are not implemented by the randomized generator. Validation is a
syntactic/import check through Qiskit; independently validate circuit
semantics, especially for composite algorithms. No hardware execution is
included or verified — and no IBM account or credentials are needed for the
included tests.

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
