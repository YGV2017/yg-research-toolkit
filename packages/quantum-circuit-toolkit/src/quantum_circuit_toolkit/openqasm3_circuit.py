from dataclasses import dataclass, field
from typing import List, Set

from .quantum_function import QuantumFunction


@dataclass
class OpenQasm3Circuit:
    """
    A data container for a single generated quantum circuit.
    """
    circuit_name: str
    header: str = "OPENQASM 3.0;\ninclude \"stdgates.inc\";"
    circuit_body: str = ""
    functions_used: Set[QuantumFunction] = field(default_factory=set)

    def build_full_qasm_string(self) -> str:
        """
        Builds the full OpenQASM 3 string for the circuit.
        """
        # Use a set to ensure function definitions are unique
        unique_functions = sorted(list(self.functions_used), key=lambda f: f.name)
        function_definitions = "\n\n".join(func.code for func in unique_functions)

        if function_definitions:
            function_definitions += "\n\n"

        return f"{self.header}\n\n{function_definitions}{self.circuit_body}"
