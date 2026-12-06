
import numpy as np

from core.pivot import pivot

TOLERANCE = 1e-9


def solve_dual_simplex(tableau, basis, max_iterations=1000):
    """
    Solve an LP using the Dual Simplex Method.

    Tableau convention:
    - Last row contains reduced costs.
    - Last column contains RHS.
    - Dual feasibility requires reduced costs >= 0.
    - Primal feasibility requires RHS >= 0.

    Objective value is returned as the negative of the
    final objective-row RHS under this convention.
    """

    tableau = np.array(tableau, dtype=float).copy()
    basis = list(basis)

    rows, cols = tableau.shape

    if rows < 2 or cols < 2:
        raise ValueError("Invalid tableau dimensions.")

    if len(basis) != rows - 1:
        raise ValueError(
            "Basis size must equal the number of constraints."
        )

    if not np.all(np.isfinite(tableau)):
        raise ValueError("Tableau must contain finite values.")

    if len(set(basis)) != len(basis):
        raise ValueError("Basic variables must be unique.")

    if any(index < 0 or index >= cols - 1 for index in basis):
        raise ValueError("Invalid basis index.")

    iterations = 0

    while iterations < max_iterations:

        # Step 1: Check dual feasibility
        objective_row = tableau[-1, :-1]

        if np.any(objective_row < -TOLERANCE):
            return {
                "status": "not_dual_feasible",
                "message": "Initial tableau is not dual feasible.",
                "iterations": iterations
            }

        # Step 2: Find negative RHS rows
        rhs = tableau[:-1, -1]

        negative_rows = [
            i for i in range(len(rhs))
            if rhs[i] < -TOLERANCE
        ]

        # All RHS values are nonnegative
        if not negative_rows:

            values = np.zeros(cols - 1)

            for i, basic_var in enumerate(basis):
                values[basic_var] = tableau[i, -1]

            return {
                "status": "optimal",
                "variables": values,
                "objective_value": -tableau[-1, -1],
                "iterations": iterations,
                "final_tableau": tableau,
                "basis": basis
            }

        # Choose the most negative RHS
        pivot_row = min(
            negative_rows,
            key=lambda i: (rhs[i], basis[i])
        )

        # Step 3: Choose entering variable
        candidates = []

        for j in range(cols - 1):

            coefficient = tableau[pivot_row, j]

            if coefficient < -TOLERANCE:

                ratio = (
                    tableau[-1, j] / abs(coefficient)
                )

                candidates.append((ratio, j))

        # No valid entering variable means infeasible
        if not candidates:
            return {
                "status": "infeasible",
                "message": "No valid entering variable exists.",
                "iterations": iterations
            }

        # Minimum ratio test
        min_ratio = min(item[0] for item in candidates)

        tied_candidates = [
            item for item in candidates
            if abs(item[0] - min_ratio) <= TOLERANCE
        ]

        pivot_col = min(item[1] for item in tied_candidates)

        # Step 4: Perform pivot
        tableau = pivot(tableau, pivot_row, pivot_col)

        basis[pivot_row] = pivot_col

        iterations += 1

    return {
        "status": "iteration_limit",
        "message": "Maximum iterations reached.",
        "iterations": iterations,
        "final_tableau": tableau,
        "basis": basis
    }
