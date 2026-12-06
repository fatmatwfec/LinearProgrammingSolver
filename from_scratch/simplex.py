
import numpy as np

from core.tableau import create_initial_tableau
from core.pivot import pivot

TOLERANCE = 1e-9


def build_tableau(A, b, c, basis):
    """
    Build a simplex tableau and make the objective row
    consistent with the current basic variables.
    """
    rows, cols = A.shape

    tableau = np.zeros((rows + 1, cols + 1))
    tableau[:rows, :cols] = A
    tableau[:rows, -1] = b
    tableau[-1, :cols] = -c

    # Make the objective row canonical
    for i, basic_var in enumerate(basis):
        tableau[-1, :] += c[basic_var] * tableau[i, :]

    return tableau


def run_simplex(tableau, basis, max_iterations=1000):
    """
    Run primal simplex using Bland's Rule
    to reduce the possibility of cycling.
    """
    iterations = 0

    while iterations < max_iterations:
        objective_row = tableau[-1, :-1]

        # Bland's Rule: smallest-index entering variable
        entering_candidates = [
            j for j in range(len(objective_row))
            if objective_row[j] < -TOLERANCE
        ]

        if not entering_candidates:
            return tableau, basis, "optimal", iterations

        pivot_col = min(entering_candidates)

        # Minimum ratio test
        ratios = []

        for i in range(len(basis)):
            coefficient = tableau[i, pivot_col]

            if coefficient > TOLERANCE:
                ratio = tableau[i, -1] / coefficient
                ratios.append((ratio, basis[i], i))

        # No leaving variable means unbounded
        if not ratios:
            return tableau, basis, "unbounded", iterations

        # Find minimum ratio
        min_ratio = min(item[0] for item in ratios)

        # Handle ties using Bland's Rule
        tied_candidates = [
            item for item in ratios
            if abs(item[0] - min_ratio) <= TOLERANCE
        ]

        _, _, pivot_row = min(
            tied_candidates,
            key=lambda item: item[1]
        )

        # Perform pivot
        tableau = pivot(tableau, pivot_row, pivot_col)
        basis[pivot_row] = pivot_col

        iterations += 1

    return tableau, basis, "iteration_limit", iterations


def solve_simplex(problem, max_iterations=1000):
    """
    Solve a linear programming problem using
    the two-phase primal simplex method.
    """
    standard = create_initial_tableau(problem)

    A = standard.A.copy()
    b = standard.b.copy()
    c = standard.c.copy()
    basis = standard.basis.copy()
    artificial = standard.artificial_indices.copy()

    total_iterations = 0

    # =========================
    # Phase I
    # =========================
    if artificial:
        phase1_c = np.zeros(len(c))

        for index in artificial:
            phase1_c[index] = -1

        tableau = build_tableau(A, b, phase1_c, basis)

        tableau, basis, status, iterations = run_simplex(
            tableau, basis, max_iterations
        )

        total_iterations += iterations

        if status != "optimal":
            return {
                "status": status,
                "message": "Phase I could not find a feasible solution.",
                "iterations": total_iterations
            }

        # Check feasibility
        if tableau[-1, -1] < -TOLERANCE:
            return {
                "status": "infeasible",
                "message": "No feasible solution exists.",
                "iterations": total_iterations
            }

        # Remove artificial variables from the basis
        rows_to_remove = []

        for i in range(len(basis)):
            if basis[i] in artificial:
                replacement = None

                for j in range(len(c)):
                    if j not in artificial:
                        if abs(tableau[i, j]) > TOLERANCE:
                            replacement = j
                            break

                if replacement is not None:
                    tableau = pivot(tableau, i, replacement)
                    basis[i] = replacement

                else:
                    # A redundant row must have zero RHS
                    if abs(tableau[i, -1]) > TOLERANCE:
                        return {
                            "status": "infeasible",
                            "message": "Inconsistent redundant constraint.",
                            "iterations": total_iterations
                        }

                    rows_to_remove.append(i)

        # Remove redundant rows
        if rows_to_remove:
            tableau = np.delete(tableau, rows_to_remove, axis=0)

            for i in sorted(rows_to_remove, reverse=True):
                basis.pop(i)

        # Remove artificial columns
        keep_columns = [
            j for j in range(len(c))
            if j not in artificial
        ]

        tableau = tableau[:, keep_columns + [len(c)]]

        old_to_new = {
            old: new for new, old in enumerate(keep_columns)
        }

        basis = [old_to_new[index] for index in basis]
        c = c[keep_columns]

    else:
        # No artificial variables are needed
        tableau = build_tableau(A, b, c, basis)

    # =========================
    # Phase II
    # =========================
    A = tableau[:-1, :-1]
    b = tableau[:-1, -1]

    tableau = build_tableau(A, b, c, basis)

    tableau, basis, status, iterations = run_simplex(
        tableau, basis, max_iterations
    )

    total_iterations += iterations

    if status != "optimal":
        return {
            "status": status,
            "message": "Simplex did not reach an optimal solution.",
            "iterations": total_iterations
        }

    # =========================
    # Extract variable values
    # =========================
    values = np.zeros(len(c))

    for i, basic_var in enumerate(basis):
        values[basic_var] = tableau[i, -1]

    # Restore original variables
    original_values = []

    for variable in standard.original_variable_map:
        if len(variable) == 1:
            original_values.append(values[variable[0]])

        else:
            plus, minus = variable
            original_values.append(values[plus] - values[minus])

    original_values = np.array(original_values)

    # Calculate original objective value
    objective_value = np.dot(
        np.array(problem.c, dtype=float),
        original_values
    )

    return {
        "status": "optimal",
        "objective_value": objective_value,
        "variables": original_values,
        "iterations": total_iterations,
        "final_tableau": tableau,
        "basis": basis
    }
