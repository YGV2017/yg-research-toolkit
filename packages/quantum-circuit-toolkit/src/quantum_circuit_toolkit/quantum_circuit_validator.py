"""Syntactic OpenQASM 3 validation by parsing with Qiskit."""

import pathlib
from qiskit import qasm3

class QuantumCircuitValidator:
    """
    Validates OpenQASM 3.0 files by attempting to parse them.
    """

    def validate(self, path: str) -> bool:
        """
        Validate a single .qasm file or all .qasm files in a directory.

        Returns True only if the path exists and every .qasm file parses as
        OpenQASM 3; semantic correctness is not checked.
        """
        p = pathlib.Path(path)
        if not p.exists():
            print(f"Error: Path does not exist: {path}")
            return False

        if p.is_dir():
            print(f"Validating all .qasm files in directory: {path}")
            qasm_files = list(p.rglob('*.qasm'))
            if not qasm_files:
                print("No .qasm files found in the directory.")
                return False

            ok = all(self._validate_file(qasm_file) for qasm_file in qasm_files)
            print("Validation complete.")
            return ok

        elif p.is_file() and p.suffix == '.qasm':
            ok = self._validate_file(p)
            print("Validation complete.")
            return ok
        else:
            print(f"Error: Path is not a directory or a .qasm file: {path}")
            return False

    def _validate_file(self, file_path: pathlib.Path):
        """
        Tries to load a single QASM file.
        """
        try:
            qasm3.load(str(file_path))
            print(f"Successfully validated: {file_path}")
            return True
        except Exception as e:
            print(f"Failed to load or validate file: {file_path}")
            print(f"  Error: {e}")
            return False
