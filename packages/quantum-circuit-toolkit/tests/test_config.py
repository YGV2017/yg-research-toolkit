from quantum_circuit_toolkit.config_quantum_circuit_generator import ConfigQuantumCircuitGenerator

def get_default_config_dict():
    """Returns a dictionary with default valid config values."""
    return {
        "seed": 42,
        "input_qubits": 2,
        "output_qubits": 2,
        "mid_outputs": 1,
        "depth": 5,
        "flow_control_chance": 0.1,
        "loop_chance": 0.1,
        "number_of_files_to_generate": 10,
    }

def test_initialization():
    """Tests the initialization of the ConfigQuantumCircuitGenerator class."""
    config_data = get_default_config_dict()
    config = ConfigQuantumCircuitGenerator(**config_data)
    assert config.seed == config_data["seed"]
    assert config.input_qubits == config_data["input_qubits"]
    print("Test passed: Successfully initialized ConfigQuantumCircuitGenerator.")

def test_save_and_load(tmp_path):
    """Tests saving the configuration to and loading it from a file."""
    config_data = get_default_config_dict()
    config = ConfigQuantumCircuitGenerator(**config_data)

    test_file = tmp_path / "test_config.json"
    config.save_to_disk(test_file)

    assert test_file.exists()

    loaded_config = ConfigQuantumCircuitGenerator.load_from_disk(test_file)

    assert loaded_config == config
    print("Test passed: Successfully saved and loaded configuration.")

def test_override():
    """Tests the override method of the ConfigQuantumCircuitGenerator class."""
    config_data = get_default_config_dict()
    config = ConfigQuantumCircuitGenerator(**config_data)

    override_data = {"seed": 123, "depth": 10}
    new_config = config.override(override_data)

    assert new_config.seed == 123
    assert new_config.depth == 10
    assert config.seed == config_data["seed"] # Original should be unchanged
    assert config.depth == config_data["depth"]
    print("Test passed: Successfully overrode configuration parameters.")
