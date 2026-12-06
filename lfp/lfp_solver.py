from lfp.transformation import transform_lfp
from from_scratch.two_phase import TwoPhaseSimplex

def solve_lfp(problem,verbose=True,tol=1e-9):
    """
    Solve a Linear Fractional Programming problem using:
    1. Charnes-Cooper transformation
    2. Two-Phase Simplex
    """
    lp_problem=transform_lfp(problem)
    n=len(problem.numerator)
    var_names=[f"y{i+1}" for i in range(n)]+["t"]
    if verbose:
        print("\n"+"="*50+"       CHARNES-COOPER TRANSFORMATION"+"="*50)
        print("\nTransformed Objective:")
        print(lp_problem.c)
        print("\nTransformed Constraints:")
        for row, sign, rhs in zip(
            lp_problem.A,
            lp_problem.constraints,
            lp_problem.b
        ):
            print(row, sign, rhs)

    solver=TwoPhaseSimplex(
        c=lp_problem.c,
        A=lp_problem.A,
        signs=lp_problem.constraints,
        b=lp_problem.b,
        sense=lp_problem.direction,
        var_names=var_names,
        verbose=verbose
    )
    result=solver.solve()
    if result["status"]!="OPTIMAL":
        return {
             "status": result["status"],
            "objective_value": None,
            "variables": None,
            "transformed_solution": result.get("solution"),
            "iterations_phase1": result["iterations_phase1"],
            "iterations_phase2": result["iterations_phase2"]
        }
    transformed_solution=result["solution"]
    t=transformed_solution["t"]
    if t <= tol:
        return {
            "status": "NO_FINITE_SOLUTION",
            "objective_value": None,
            "variables": None,
            "transformed_solution": transformed_solution,
            "iterations_phase1": result["iterations_phase1"],
            "iterations_phase2": result["iterations_phase2"]
        }
    original_variables={}
    for i in range(n):
        y_value=transformed_solution[f"y{i+1}"]
        original_variables[f"x{i+1}"]=y_value/t

    numerator_value=problem.alpha
    denominator_value=problem.beta
    for i in range(n):
        x_value=original_variables[f"x{i+1}"]
        numerator_value+=problem.numerator[i]*x_value   
        denominator_value+=problem.denominator[i]*x_value   

    if denominator_value <= tol:
         raise ValueError("The original objective denominator must be positive.")
    objective_value=numerator_value/denominator_value
    return {
        "status": "OPTIMAL",
        "objective_value": objective_value,
        "variables": original_variables,
        "transformed_solution": transformed_solution,
        "t": t,
        "iterations_phase1": result["iterations_phase1"],
        "iterations_phase2": result["iterations_phase2"]
    }