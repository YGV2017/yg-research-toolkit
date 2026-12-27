from dataclasses import dataclass, fields
from typing import Optional

@dataclass(frozen=True)
class QuantumFunction:
    """Represents a quantum function written in QASM3."""
    name: str
    description: str
    code: str
    num_inputs: Optional[int] = None
    num_outputs: Optional[int] = None
    control_input: Optional[str] = None
    # Parameters are the number of parameters that the function take
    parameters: Optional[int] = None
    size: Optional[int] = None

    def __post_init__(self):
        # Convert any list fields to tuples to maintain immutability
        for field in fields(self):
            value = getattr(self, field.name)
            if isinstance(value, list):
                object.__setattr__(self, field.name, tuple(value))


    def __repr__(self):
        return f"""QuantumFunction(name='{self.name}', size={self.size})"""
