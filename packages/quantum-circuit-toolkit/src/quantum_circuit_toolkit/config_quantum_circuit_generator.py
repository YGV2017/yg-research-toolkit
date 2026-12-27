import json
from pathlib import Path
from pydantic import BaseModel, Field
from typing import Optional, Dict, Any

class ConfigQuantumCircuitGenerator(BaseModel):
    """
    Configuration class for the quantum circuit generator, derived from Pydantic's BaseModel.

    This class holds the configuration parameters for generating quantum circuits.
    It includes parameters for the generator's behavior and for managing output files.
    """
    # Initial configuration parameters
    seed: int = Field(..., description="Seed for the random number generator.")
    input_qubits:  int = Field(..., ge=1, description="Number of input qubits for the circuit.")
    output_qubits: int = Field(..., ge=1, description="Number of output qubits for the circuit.")
    mid_outputs: int = Field(..., ge=0, description="Number of mid-circuit measurements.")
    depth: int = Field(..., ge=1, description="The depth of the quantum circuit.")
    flow_control_chance: float = Field(..., ge=0.0, le=1.0, description="The probability of including flow control constructs.")
    loop_chance: float = Field(..., ge=0.0, le=1.0, description="The probability of including loops.")
    number_of_files_to_generate: int = Field(..., ge=1, description="The total number of quantum circuit files to generate.")
    prefix_for_output_directory: str = Field("quantum_circuit", description="Prefix for the output directory name.")
    prefix_for_path_where_to_create_the_output_directory: str = Field("output", description="The path where the output directory will be created.")
    configuration_filename: str = Field("config", description="The name of the configuration file.")
    # bypass_input_limit: bool = Field(False, description=" If  this field is True, it would not limit the mnumber of inputs to generate a gate")

    # Runtime generated parameters
    number_of_files_generated: Optional[int] = Field(None, description="The number of files that have been generated so far.")
    time_prefix_for_generation: Optional[str] = Field(None, description="A timestamp prefix for the generation run.")

    def save_to_disk(self, path: Path):
        """Saves the configuration to a JSON file."""
        with open(path, "w") as f:
            f.write(self.model_dump_json(indent=4))

    @classmethod
    def load_from_disk(cls, path: Path) -> "ConfigQuantumCircuitGenerator":
        """Loads the configuration from a JSON file."""
        with open(path, "r") as f:
            data = f.read()
        return cls.model_validate_json(data)

    def override(self, override_params: Dict[str, Any]) -> "ConfigQuantumCircuitGenerator":
        """Overrides configuration parameters and returns a new instance."""
        return self.model_copy(update=override_params)
