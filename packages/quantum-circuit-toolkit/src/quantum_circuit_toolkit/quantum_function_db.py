import json
import os
from typing import Optional, List, Dict

from .quantum_function import QuantumFunction


class QuantumFunctionDB:
    """A database for quantum functions, loaded from JSON files."""

    def __init__(self):
        self._functions: Dict[str, QuantumFunction] = {}

    def load_file(self, file_path: str):
        """Loads quantum functions from a single JSON file."""
        try:
            with open(file_path, 'r') as f:
                data = json.load(f)
                for item in data:
                    function = QuantumFunction(**item)
                    self._functions[function.name] = function
        except FileNotFoundError:
            print(f"Error: File not found at {file_path}")
        except json.JSONDecodeError:
            print(f"Error: Could not decode JSON from {file_path}")

    def load_files(self, file_paths: List[str]):
        """Loads quantum functions from a list of JSON files."""
        for file_path in file_paths:
            self.load_file(file_path)

    def load_directory(self, dir_path: str):
        """Loads all quantum functions from a directory containing .json files."""
        if not os.path.isdir(dir_path):
            print(f"Error: Directory not found at {dir_path}")
            return

        for filename in os.listdir(dir_path):
            if filename.endswith('.json'):
                self.load_file(os.path.join(dir_path, filename))

    def get_function(self, name: str) -> Optional[QuantumFunction]:
        """Retrieves a quantum function by its name."""
        return self._functions.get(name)

    def find_functions_by_size(self, size: int) -> List[QuantumFunction]:
        """Finds all quantum functions that operate on a specific number of qubits."""
        return [func for func in self._functions.values() if func.size == size]

    def get_all_functions(self) -> List[QuantumFunction]:
        """Returns a list of all loaded quantum functions."""
        return list(self._functions.values())

    def __len__(self):
        return len(self._functions)

    def __repr__(self):
        return f"QuantumFunctionDB(functions={len(self)})"
