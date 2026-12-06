
def adapt_two_phase_result(result):
    """
    Convert TwoPhaseSimplex output into the common result format.
    """
    return {
        "status": str(result["status"]).lower(),
        "objective_value": result.get("optimal_value"),
        "variables": result.get("solution"),
        "iterations": (
            result.get("iterations_phase1", 0)
            + result.get("iterations_phase2", 0)
        ),
        "iterations_phase1": result.get("iterations_phase1", 0),
        "iterations_phase2": result.get("iterations_phase2", 0),
    }


def adapt_dual_simplex_result(result, variable_count):
    values = result.get("variables")

    if values is None:
        return {
            "status": result["status"],
            "objective_value": None,
            "variables": None,
            "iterations": result.get("iterations", 0)
        }

    return {
        "status": result["status"],
        "objective_value": result["objective_value"],
        "variables": {
            f"x{i + 1}": float(values[i])
            for i in range(variable_count)
        },
        "iterations": result.get("iterations", 0)
    }

