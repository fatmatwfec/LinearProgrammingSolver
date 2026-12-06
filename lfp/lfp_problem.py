from dataclasses import dataclass
from typing import List

@dataclass
class LFPProblem:
    numerator: List[float]
    denominator: List[float]
    alpha: float
    beta: float
    A: List[List[float]]
    b: List[float]
    constraints: List[str]
    direction: str="max"

    def validate(self):
        if not self.numerator:
            raise ValueError("Numerator cannot be empty.")
        if len(self.numerator) != len(self.denominator):
            raise ValueError("Numerator and denominator must have the same variables.")
        if len(self.A) != len(self.b):
            raise ValueError("Number of constraints must match the number of b values.")
        if len(self.constraints) != len(self.A):
            raise ValueError("Each constraint must have a sign")

        num_vars = len(self.numerator)
        for row in self.A:
            if len(row) != num_vars:
                raise ValueError("Invalid number of variables in constraints")

        if any(sign not in ['<=', '>=', '='] for sign in self.constraints):
            raise ValueError("Constraints must be one of '<=', '>=', or '='.")
        if self.direction not in ['max', 'min']:
            raise ValueError("Direction must be either 'max' or 'min'.")

        return True
    