from dataclasses import dataclass
import math
from typing import List, Optional

@dataclass
class LinearProgrammingProblem:
    c: List[float] 
    A: List[List[float]]
    b: List[float]
    constraints: List[str]  
    direction: str = "max"  
    variable_types: Optional[List[str]] = None
    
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
        
        values = self.c + self.b
        for row in self.A:
            values.extend(row)

        if not all(math.isfinite(float(v)) for v in values):
            raise ValueError("All coefficients must be finite numbers.")

        # Default: all variables are non-negative
        if self.variable_types is None:
            self.variable_types = ["nonnegative"] * len(self.c)

        # Check variable types
        if len(self.variable_types) != len(self.c):
            raise ValueError(
                "Number of variable types must match number of variables."
            )

        allowed_types = ["nonnegative", "free"]

        if any(v not in allowed_types for v in self.variable_types):
            raise ValueError(
                "Variable types must be 'nonnegative' or 'free'."
            )
        return True    