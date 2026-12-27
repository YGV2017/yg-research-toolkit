"""Edge cases for the gate database and QASM validator."""
from importlib.resources import as_file, files

import pytest
import pydantic

from quantum_circuit_toolkit import ConfigQuantumCircuitGenerator, QuantumFunctionDB
from quantum_circuit_toolkit.quantum_circuit_validator import QuantumCircuitValidator

VALID_QASM = 'OPENQASM 3.0;\ninclude "stdgates.inc";\nqubit[1] q;\nh q;\n'


def test_missing_gate_function_returns_none():
    assert QuantumFunctionDB().get_function("does_not_exist") is None


def test_empty_database_loads_nothing(tmp_path):
    database = QuantumFunctionDB()
    database.load_directory(str(tmp_path))
    assert len(database) == 0


def test_shipped_gate_database_loads():
    database = QuantumFunctionDB()
    with as_file(files("quantum_circuit_toolkit").joinpath("gate_database")) as path:
        database.load_directory(str(path))
    assert len(database) == 34


def test_validator_accepts_valid_qasm(tmp_path):
    circuit = tmp_path / "valid.qasm"
    circuit.write_text(VALID_QASM, encoding="utf-8")
    assert QuantumCircuitValidator().validate(str(circuit)) is True


def test_validator_rejects_invalid_qasm(tmp_path):
    circuit = tmp_path / "invalid.qasm"
    circuit.write_text("this is not qasm\n", encoding="utf-8")
    assert QuantumCircuitValidator().validate(str(circuit)) is False


def test_validator_rejects_missing_path(tmp_path):
    assert QuantumCircuitValidator().validate(str(tmp_path / "nope.qasm")) is False


def test_config_rejects_nonpositive_qubits():
    with pytest.raises(pydantic.ValidationError):
        ConfigQuantumCircuitGenerator(seed=1, input_qubits=0, output_qubits=1,
                                      mid_outputs=0, depth=1, flow_control_chance=0,
                                      loop_chance=0, number_of_files_to_generate=1)
