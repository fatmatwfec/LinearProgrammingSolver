
import numpy as np

from core.problem import LinearProgrammingProblem
from from_scratch.simplex import solve_simplex
from from_scratch.dual_simplex import solve_dual_simplex


TOLERANCE = 1e-9


def fractional_part(value):
    """Calculate the fractional part, including for negative numbers."""
    return value - np.floor(value)


def all_integers(values):
    """Check whether all values are integers."""
    return np.all(
        np.abs(values - np.round(values)) <= TOLERANCE
    )


def GomoryCuttingPlane(c, A, b, max_cuts=100,
                       max_iterations=1000):

    """
    Solve a pure integer linear programming problem
    using Gomory's Cutting Plane Method.

    Assumptions:
        - Maximization problem.
        - All decision variables are nonnegative integers.
        - All constraints are <=.
        - Constraint coefficients and RHS values are integers.
    """

    # =========================
    # Step 1: Validate input
    # =========================

    c = np.array(c, dtype=float)
    A = np.array(A, dtype=float)
    b = np.array(b, dtype=float)

    if A.ndim != 2 or b.ndim != 1 or c.ndim != 1:
        raise ValueError("Invalid input dimensions.")

    if A.shape[1] != len(c) or A.shape[0] != len(b):
        raise ValueError("Incompatible dimensions.")

    if len(c) == 0 or len(b) == 0:
        raise ValueError("Problem cannot be empty.")

    if not (
        np.all(np.isfinite(c))
        and np.all(np.isfinite(A))
        and np.all(np.isfinite(b))
    ):
        raise ValueError("All coefficients must be finite.")

    if not all_integers(A) or not all_integers(b):
        raise ValueError(
            "Pure integer Gomory requires integer constraint coefficients and RHS."
        )

    if np.any(b < -TOLERANCE):
        raise ValueError(
            "This implementation requires nonnegative RHS values."
        )

    # =========================
    # Step 2: Solve LP relaxation
    # =========================

    problem = LinearProgrammingProblem(
        c=c.tolist(),
        A=A.tolist(),
        b=b.tolist(),
        constraints=["<="] * len(b),
        direction="max"
    )

    initial_result = solve_simplex(problem)

    if initial_result["status"] != "optimal":
        return {
            "status": initial_result["status"],
            "message": "Initial LP relaxation could not be solved.",
            "iterations": initial_result.get("iterations", 0),
            "cuts": 0
        }

    tableau = np.array(
        initial_result["final_tableau"],
        dtype=float
    ).copy()

    basis = list(initial_result["basis"])

    total_iterations = initial_result["iterations"]
    cuts = 0

    # =========================
    # Step 3: Gomory loop
    # =========================

    while cuts < max_cuts:

        rows, cols = tableau.shape

        # Extract original decision variable values
        values = np.zeros(len(c))

        for i, basic_var in enumerate(basis):
            if basic_var < len(c):
                values[basic_var] = tableau[i, -1]

        # Check whether the integer solution is found
        if all_integers(values):

            integer_values = np.round(values).astype(int)

            return {
                "status": "optimal",
                "variables": integer_values,
                "objective_value": float(
                    np.dot(c, integer_values)
                ),
                "iterations": total_iterations,
                "cuts": cuts,
                "final_tableau": tableau,
                "basis": basis
            }

        # =========================
        # Step 4: Select fractional row
        # =========================

        best_row = -1
        max_frac = 0.0

        for i in range(rows - 1):

            rhs_value = tableau[i, -1]
            frac = fractional_part(rhs_value)

            if frac > max_frac + TOLERANCE:
                max_frac = frac
                best_row = i

        if best_row == -1:
            return {
                "status": "numerical_error",
                "message": "No fractional basic row was found.",
                "iterations": total_iterations,
                "cuts": cuts
            }

        # =========================
        # Step 5: Construct Gomory cut
        # =========================

        new_row = []

        for j in range(cols - 1):

            coefficient = tableau[best_row, j]

            frac = fractional_part(coefficient)

            new_row.append(-frac)

        # Insert the new slack column BEFORE the RHS
        tableau = np.column_stack((
            tableau[:, :-1],
            np.zeros(rows),
            tableau[:, -1]
        ))

        # Coefficient of the new slack variable
        new_row.append(1.0)

        # RHS of Gomory cut
        new_rhs = -max_frac

        new_row.append(new_rhs)

        # Add the new constraint
        tableau = np.vstack((
            tableau,
            np.array(new_row, dtype=float)
        ))

        # Add new slack variable to basis
        new_slack_index = tableau.shape[1] - 2

        basis.append(new_slack_index)

        cuts += 1

        # =========================
        # Step 6: Dual Simplex
        # =========================

        dual_result = solve_dual_simplex(
            tableau,
            basis,
            max_iterations=max_iterations
        )

        total_iterations += dual_result["iterations"]

        if dual_result["status"] != "optimal":

            return {
                "status": dual_result["status"],
                "message": dual_result.get(
                    "message",
                    "Dual Simplex failed."
                ),
                "iterations": total_iterations,
                "cuts": cuts
            }

        # Update tableau and basis
        tableau = dual_result["final_tableau"]
        basis = dual_result["basis"]

    return {
        "status": "iteration_limit",
        "message": "Maximum number of cuts reached.",
        "iterations": total_iterations,
        "cuts": cuts,
        "final_tableau": tableau,
        "basis": basis
    }
