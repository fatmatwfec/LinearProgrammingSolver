import math

def _normalize_status(status):
    """Normalize solver status for comparison."""
    if status is None:
        return None
    return str(status).strip().upper()

def _normalize_variables(variables):
    """
    Convert variable values into a dictionary.

    Supports:
        {"x1": 2, "x2": 3}
        [2, 3]
    """
    if variables is None:
        return None

    if hasattr(variables, "tolist"):
        variables = variables.tolist()
        
    if isinstance(variables,dict):
        return{str(name):float(value) for name ,value in variables.items()}

    if isinstance(variables,(list,tuple)):
        return{f"x{i+1}":float(value) for i,value in enumerate(variables)}
    raise ValueError("Variables must be a dictionary or a list.")

def compare_solutions(manual_result, library_result, tol=1e-6):
    """
    Compare manual solver result with SciPy result.

    Parameters:
        manual_result: Result from the manual solver.
        library_result: Result from SciPy solver.
        tol: Numerical tolerance.

    Returns:
        Dictionary containing comparison details.
    """
    manual_status = _normalize_status(manual_result.get("status"))
    library_status = _normalize_status(library_result.get("status"))

    status_match = manual_status == library_status

    manual_objective = manual_result.get("objective_value")
    library_objective = library_result.get("objective_value")

    objective_match = None

    if manual_status == "OPTIMAL" and library_status == "OPTIMAL":
        if manual_objective is not None and library_objective is not None:
            objective_match = math.isclose(
                float(manual_objective),
                float(library_objective),
                rel_tol=tol,
                abs_tol=tol
            )

    manual_variables = _normalize_variables(manual_result.get("variables"))
    library_variables = _normalize_variables(library_result.get("variables"))

    variables_match = None
    variable_comparison = {}

    if manual_status == "OPTIMAL" and library_status == "OPTIMAL":
        if manual_variables is not None and library_variables is not None:
            all_names = set(manual_variables) | set(library_variables)
            variables_match = True

            for name in sorted(all_names):

                manual_value = manual_variables.get(name)
                library_value = library_variables.get(name)

                match = (
                    manual_value is not None
                    and library_value is not None
                    and math.isclose(
                        manual_value,
                        library_value,
                        rel_tol=tol,
                        abs_tol=tol
                    )
                )

                variable_comparison[name] = {
                    "manual": manual_value,
                    "library": library_value,
                    "match": match
                }

                if not match:
                    variables_match = False

    checks = [status_match]

    if objective_match is not None:
        checks.append(objective_match)

    if variables_match is not None:
        checks.append(variables_match)

    all_match = all(checks)

    return {
        "status_match": status_match,
        "objective_match": objective_match,
        "variables_match": variables_match,
        "variable_comparison": variable_comparison,
        "all_match": all_match,
        "manual_status": manual_status,
        "library_status": library_status,
        "manual_objective": manual_objective,
        "library_objective": library_objective
    }


def print_comparison(comparison):
    """Print comparison results in a readable format."""

    print("\n========== SOLVER COMPARISON ==========")
    print(
        f"Status Match: {comparison['status_match']}"
    )
    print(
        f"Objective Match: {comparison['objective_match']}"
    )
    print(
        f"Variables Match: {comparison['variables_match']}"
    )
    print("\nObjective Values:")
    print(
        f"Manual: {comparison['manual_objective']}"
    )
    print(
        f"Library: {comparison['library_objective']}"
    )
    print("\nVariable Comparison:")

    for name, values in comparison["variable_comparison"].items():

        print(
            f"{name}: "
            f"Manual = {values['manual']}, "
            f"Library = {values['library']}, "
            f"Match = {values['match']}"
        )

    print("\nFinal Result:")

    if comparison["all_match"]:
        print("Both solvers produced matching results.")
    else:
        print("The solver results do not match.")

    print("=======================================\n")