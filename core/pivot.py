import numpy as np

def pivot(tableau, pivot_row, pivot_col, tolerance=1e-9):
    """
    Perform one pivot operation on a simplex tableau.

    Parameters:
        tableau: The complete tableau (including objective row and RHS).
        pivot_row: Index of the pivot row.
        pivot_col: Index of the pivot column.
        tolerance: Small value used to detect zero pivots.

    Returns:
        A new tableau after performing the pivot operation.
    """

    tableau = np.array(tableau, dtype=float).copy()

    rows, cols = tableau.shape

    if not (0 <= pivot_row < rows - 1):
        raise ValueError("Invalid pivot row.")

    if not (0 <= pivot_col < cols - 1):
        raise ValueError("Invalid pivot column.")

    pivot_element = tableau[pivot_row, pivot_col]

    if abs(pivot_element) < tolerance:
        raise ValueError("Pivot element cannot be zero.")

    # Step 1: Make the pivot element equal to 1
    tableau[pivot_row, :] /= pivot_element

    # Step 2: Make all other elements in pivot column equal to 0
    for row in range(rows):
        if row != pivot_row:
            factor = tableau[row, pivot_col]
            tableau[row, :] -= factor * tableau[pivot_row, :]

    return tableau
