import numpy as np

def create_initial_tabbleau(problem):
    problem.validate()
    if problem.direction != "max":
        raise ValueError("Only maximization problems are supported for this version")
    if any(sign != "<=" for sign in problem.constraints):
        raise ValueError("Only <= constraints are supported for this version")
    if 