from importlib.resources import as_file, files

from qiskit import qasm3

from quantum_circuit_toolkit import ConfigQuantumCircuitGenerator, QuantumCircuitGeneratorV1, QuantumFunctionDB
from quantum_circuit_toolkit.quantum_function import QuantumFunction


def test_gate_database_and_circuit_generation():
    database = QuantumFunctionDB()
    with as_file(files("quantum_circuit_toolkit").joinpath("gate_database")) as path:
        database.load_directory(str(path))
    assert len(database) == 34
    assert isinstance(database.get_function("bell_state_2"), QuantumFunction)
    config = ConfigQuantumCircuitGenerator(seed=42, input_qubits=4, output_qubits=4, mid_outputs=0,
                                           depth=4, flow_control_chance=0, loop_chance=0,
                                           number_of_files_to_generate=30)
    generator = QuantumCircuitGeneratorV1(config, database)
    for index in range(30):
        generated = generator._generate_single_circuit(index)
        assert qasm3.loads(generated.build_full_qasm_string()).num_qubits == 4
