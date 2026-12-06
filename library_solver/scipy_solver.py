from scipy.optimize import linprog
from core.problem import LinearProgrammingProblem

def solve_with_scipy(problem,method="highs"):
    """
    Solve a Linear Programming Problem using SciPy.

    Parameters:
        problem: LinearProgrammingProblem object.
        method: SciPy solver method.
                Supported: highs, highs-ds, highs-ipm.

    Returns:
        Dictionary containing the solution and solver information.
    """
    problem.validate()
    allowed_methods = ["highs", "highs-ds", "highs-ipm"]

    if method not in allowed_methods:
        raise ValueError(f"Invalid method. Supported methods: {allowed_methods}")
    
    c = list(problem.c)

    if problem.direction == "max":
        c = [-value for value in c]

    A_ub = []
    b_ub = []
    A_eq = []
    b_eq = []

    for row,rhs,sign  in zip(problem.A, problem.b, problem.constraints):
        if sign == "<=":
            A_ub.append(row)
            b_ub.append(rhs)
        elif sign == ">=":
            A_ub.append([-value for value in row])
            b_ub.append(-rhs)
        elif sign == "=":
            A_eq.append(row)
            b_eq.append(rhs)

    bounds=[]
    for var_type in problem.variable_types:
        if var_type == "nonnegative":
            bounds.append((0, None))
        elif var_type == "free":
            bounds.append((None, None))

    result = linprog(
        c=c,
        A_ub=A_ub if A_ub else None,
        b_ub=b_ub if b_ub else None,
        A_eq=A_eq if A_eq else None,
        b_eq=b_eq if b_eq else None,
        bounds=bounds,
        method=method
    )

    status_mapping = {
        0: "OPTIMAL",
        1: "LIMIT_REACHED",
        2: "INFEASIBLE",
        3: "UNBOUNDED",
        4: "NUMERICAL_ISSUES"
    }          
    status = status_mapping.get(result.status, "UNKNOWN")
    objective_value =None
    variables = None

    if result.x is not None:
        variables = {f"x{i+1}": float(value) for i, value in enumerate(result.x)}
    if result.success:
        objective_value = float(
            sum(coefficient * value for coefficient, value in zip(problem.c, result.x))
        )
    return {
        "status": status,
        "objective_value": objective_value,
        "variables": variables,
        "method": method,
        "iterations": getattr(result, "nit", None),
        "message": result.message 
    }  