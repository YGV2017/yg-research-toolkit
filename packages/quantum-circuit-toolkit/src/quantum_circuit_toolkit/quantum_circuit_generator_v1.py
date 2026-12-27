import random
import datetime
import pathlib
import uuid
from typing import List

# import os
# import sys
# sys.path.insert(0, os.path.join(os.path.dirname(__file__), '..'))


from .config_quantum_circuit_generator import ConfigQuantumCircuitGenerator
from .quantum_function_db import QuantumFunctionDB
from .openqasm3_circuit import OpenQasm3Circuit

class QuantumCircuitGeneratorV1:
    """
    Generates quantum circuits in OpenQASM 3 format based on a configuration.
    """

    def __init__(self, config: ConfigQuantumCircuitGenerator, q_func_db: QuantumFunctionDB):
        """
        Initializes the generator.

        Args:
            config: The configuration object.
            q_func_db: The database of quantum functions.
        """
        self.config = config
        self.q_func_db = q_func_db
        self.rng = random.Random(config.seed)
        self.available_qubits: List[int] = []

    def generate_circuits(self):
        """
        Main entry point to generate all circuits.
        """
        output_dir = self._create_output_directory()
        config_path = output_dir / f"{self.config.configuration_filename}.json"
        self.config.save_to_disk(config_path)
        print(f"Configuration saved to {config_path}")

        for i in range(self.config.number_of_files_to_generate):
            circuit = self._generate_single_circuit(i)
            qasm_content = circuit.build_full_qasm_string()

            output_filename = output_dir / f"{circuit.circuit_name}.qasm"
            with open(output_filename, "w") as f:
                f.write(qasm_content)
            print(f"Generated circuit {i+1}: {output_filename}")

    def _generate_single_circuit(self, circuit_index: int) -> OpenQasm3Circuit:
        """
        Generates a single quantum circuit.
        """
        circuit_name = (
            f"circuit_q{self.config.input_qubits}_d{self.config.depth}_{circuit_index}"
        )
        circuit = OpenQasm3Circuit(circuit_name=circuit_name)

        body = []
        body.append(f"qubit[{self.config.input_qubits}] q;")
        body.append(f"bit[{self.config.output_qubits}] c;")
        body.append("")

        self.available_qubits = list(range(self.config.input_qubits))

        for _ in range(self.config.depth):
            qubits_this_level = self.available_qubits.copy()
            self.rng.shuffle(qubits_this_level)

            while qubits_this_level:
                # Check if we have enough qubits for multi-qubit gates
                max_available_qubits = len(qubits_this_level)
                # Decide gate size based on available qubits (prefer smaller gates)
                if max_available_qubits >= 3:
                    gate_size = self.rng.choices([1, 2, 3], weights=[0.6, 0.3, 0.1], k=1)[0]
                elif max_available_qubits == 2:
                    gate_size = self.rng.choices([1, 2], weights=[0.7, 0.3], k=1)[0]
                else:
                    gate_size = 1

                # Find a function that matches the desired gate size
                possible_funcs = self.q_func_db.find_functions_by_size(gate_size)
                if possible_funcs:
                    chosen_func = self.rng.choice(possible_funcs)
                    circuit.functions_used.add(chosen_func)

                    # Now select exactly the number of qubits that the function needs
                    selected_qubits = [qubits_this_level.pop() for _ in range(chosen_func.size)]

                    qubit_args = ", ".join([f"q[{i}]" for i in selected_qubits])
                    func_name = chosen_func.name
                    if chosen_func.parameters > 0:
                        func_name += '('
                        for i in range(chosen_func.parameters):
                            func_name += ', ' if i>0 else ''
                            func_name += str(self._gen_parameter_val())
                        func_name += ')'
                    body.append(f"{func_name} {qubit_args};")
                else: # Fallback to single qubit gates if no custom function found
                    # Handle one qubit with a standard 1-qubit gate
                    if qubits_this_level:
                        qubit_to_handle = qubits_this_level.pop()

                    # Find a standard 1-qubit gate
                    std_gate_funcs = self.q_func_db.find_functions_by_size(1)
                    if std_gate_funcs:
                        chosen_gate = self.rng.choice(std_gate_funcs)
                        body.append(f"{chosen_gate.name} q[{qubit_to_handle}];")
                    else: # Ultimate fallback
                        body.append(f"h q[{qubit_to_handle}];")


            body.append("barrier;")
            body.append("")

        # Add measurement
        body.append("c = measure q;")

        circuit.circuit_body = "\n".join(body)
        return circuit

    def _gen_parameter_val(self):
        return self.rng.uniform(-1.0,1.0)


    def _create_output_directory(self) -> pathlib.Path:
        """
        Creates the output directory for the generated circuits.
        """
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        dir_name = f"{self.config.prefix_for_output_directory}_{timestamp}"

        base_path = pathlib.Path(self.config.prefix_for_path_where_to_create_the_output_directory)
        output_dir = base_path / dir_name

        output_dir.mkdir(parents=True, exist_ok=True)
        print(f"Output directory created: {output_dir}")
        return output_dir


    def generate_circuits_for_quantum_gates(self) -> List[str]:
        """
        Generates a circuit for each loaded quantum function and returns a dictionary of circuits as strings.

        Returns:
            List[str]: A list of strings, each containing a quantum circuit in OpenQASM 3 format.
        """
        import re

        circuits = {}

        names_pattern = r'gate\s+\w+\s+([^{]+)'
        parameter_names_pattern = r'gate\s+\w+\(([^)]+)\)\s+([^{]+)'
        # Non Geady
        # pattern = r'{(.*?)}'
        # Gready
        pattern = r'{(.*)}'


        for func in self.q_func_db.get_all_functions():
            circuit_name = f"circuit_{func.name}"
            circuit = OpenQasm3Circuit(circuit_name=circuit_name)

            body = []

            if func.parameters > 0:
                names_matches = re.findall(parameter_names_pattern, func.code)
                parameter_list = [p.strip() for p in names_matches[0][0].split(",")]
                names_matches = [n.strip() for n in names_matches[0][1].split(",")]
                for p in parameter_list:
                    body.append(f"input float[64] {p};")
            else :
                names_matches = re.findall(names_pattern, func.code)

                names_matches = [n.strip() for n in names_matches[0].split(",")]


            for i,n in enumerate(names_matches):
                body.append(f"qubit {n};")
                body.append(f"bit c{i};")

            matches = re.findall(pattern,  func.code, re.DOTALL)
            for match in matches:
                body.append(match)


            # body.append(f"qubit[{func.size}] q;")
            # body.append(f"bit[{func.size}] c;")
            body.append("")

            # Add the function to the circuit
            qubit_args = ", ".join([f"q[{i}]" for i in range(func.size)])
            func_name = func.name
            if func.parameters > 0:
                func_name += '('
                for i in range(func.parameters):
                    func_name += ', ' if i>0 else ''
                    func_name += parameter_list[i]
                    # func_name += str(self._gen_parameter_val())
                func_name += ')'
            # body.append(f"{func_name} {qubit_args};")

            # # Add measurement
            # body.append("c = measure q;")
            for i,n in enumerate(names_matches):
                body.append(f"c{i} = measure {n};")

            circuit.circuit_body = "\n".join(body)
            circuits[func_name]= circuit.build_full_qasm_string()

        return circuits
