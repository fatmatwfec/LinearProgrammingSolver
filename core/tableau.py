
from dataclasses import dataclass
import numpy as np


@dataclass
class StandardForm:
    A: np.ndarray
    b: np.ndarray
    c: np.ndarray
    basis: list
    variable_names: list
    artificial_indices: list
    original_variable_map: list
    direction: str


def create_initial_tableau(problem):
    problem.validate()

    A = np.array(problem.A, dtype=float)
    b = np.array(problem.b, dtype=float)
    c = np.array(problem.c, dtype=float)

    # Convert minimization into maximization
    if problem.direction == "min":
        c = -c

    rows, cols = A.shape

    # Handle unrestricted variables
    new_columns = []
    variable_names = []
    original_variable_map = []

    for j in range(cols):
        if problem.variable_types[j] == "free":
            new_columns.append(A[:, j])
            new_columns.append(-A[:, j])

            variable_names.extend([f"x{j+1}_plus",
                                    f"x{j+1}_minus"])

            original_variable_map.append(
                (len(variable_names)-2, len(variable_names)-1)
            )

        else:
            new_columns.append(A[:, j])
            variable_names.append(f"x{j+1}")

            original_variable_map.append(
                (len(variable_names)-1,)
            )

    A = np.column_stack(new_columns)

    # Transform objective coefficients
    new_c = []

    for j in range(cols):
        if problem.variable_types[j] == "free":
            new_c.extend([c[j], -c[j]])
        else:
            new_c.append(c[j])

    c = np.array(new_c, dtype=float)

    basis = []
    artificial_indices = []

    # Add slack, surplus and artificial variables
    for i in range(rows):

        # Make RHS non-negative
        if b[i] < 0:
            A[i] = -A[i]
            b[i] = -b[i]

            if problem.constraints[i] == "<=":
                problem_sign = ">="
            elif problem.constraints[i] == ">=":
                problem_sign = "<="
            else:
                problem_sign = "="

        else:
            problem_sign = problem.constraints[i]

        if problem_sign == "<=":

            new_col = np.zeros(rows)
            new_col[i] = 1

            A = np.column_stack((A, new_col))
            c = np.append(c, 0)

            variable_names.append(f"s{i+1}")
            basis.append(A.shape[1] - 1)

        elif problem_sign == ">=":

            # Add surplus variable
            new_col = np.zeros(rows)
            new_col[i] = -1

            A = np.column_stack((A, new_col))
            c = np.append(c, 0)

            variable_names.append(f"e{i+1}")

            # Add artificial variable
            new_col = np.zeros(rows)
            new_col[i] = 1

            A = np.column_stack((A, new_col))
            c = np.append(c, 0)

            variable_names.append(f"a{i+1}")

            basis.append(A.shape[1] - 1)
            artificial_indices.append(A.shape[1] - 1)

        else:

            # Equality constraint needs an artificial variable
            new_col = np.zeros(rows)
            new_col[i] = 1

            A = np.column_stack((A, new_col))
            c = np.append(c, 0)

            variable_names.append(f"a{i+1}")

            basis.append(A.shape[1] - 1)
            artificial_indices.append(A.shape[1] - 1)

    return StandardForm(
        A=A,
        b=b,
        c=c,
        basis=basis,
        variable_names=variable_names,
        artificial_indices=artificial_indices,
        original_variable_map=original_variable_map,
        direction=problem.direction
    )


# Keep the old function name for compatibility
create_initial_tabbleau = create_initial_tableau
