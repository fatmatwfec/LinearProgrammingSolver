from dataclasses import dataclass
from typing import List

@dataclass
class LinearProgrammingProblem:
    c: List[float] 
    A: List[List[float]]
    b: List[float]
    constraints: List[str]  
    direction: str = "max"  

    def validate(self):
        if not self.c:
            raise ValueError("Objective function cannot be empty.")
        if len(self.A) != len(self.b):
            raise ValueError("Number of constraints must match the number of b values.")
        if len(self.A) != len(self.constraints):
            raise ValueError("Number of constraints must match the number of constraint types.")
        for row in self.A:
            if len(row) != len(self.c):
                raise ValueError("Each constraint must have the same number of coefficients as the objective function.")
        if any(sign not in ["<=",">=","="] for sign in self.constraints):
            raise ValueError("invalid constraint sign")
        if self.direction not in ["max","min"]:
            raise ValueError("Direction must be max or min")

        return True    