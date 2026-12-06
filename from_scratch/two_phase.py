"""
Two-Phase Simplex Method Solver for Linear Programming (LP)
Includes an Equation Parser to solve LP problems directly from text input.
"""

from __future__ import annotations

import re
from typing import Dict, List, Optional, Sequence, Tuple, Union
import numpy as np


class TwoPhaseSimplex:
    """
    Solves Linear Programming problems using the Two-Phase Simplex Method.

    Parameters
    ----------
    c : Sequence[float]
        Coefficients of the objective function.
    A : Sequence[Sequence[float]]
        Constraint coefficient matrix (m x n).
    signs : Sequence[str]
        Constraint operators ('<=', '>=', '=').
    b : Sequence[float]
        Right-hand side values of constraints.
    sense : str, default='max'
        Optimization direction: 'max' or 'min'.
    var_names : Optional[Sequence[str]], default=None
        Custom variable names (defaults to ['x1', 'x2', ...]).
    verbose : bool, default=True
        If True, prints the tableau at every iteration of Phase I and Phase II.
    tol : float, default=1e-9
        Numerical tolerance for floating-point comparisons.
    """

    def __init__(
        self,
        c: Sequence[float],
        A: Sequence[Sequence[float]],
        signs: Sequence[str],
        b: Sequence[float],
        sense: str = "max",
        var_names: Optional[Sequence[str]] = None,
        verbose: bool = True,
        tol: float = 1e-9,
    ) -> None:
        self.orig_c = np.array(c, dtype=float)
        self.A = np.array(A, dtype=float)
        self.signs = list(signs)
        self.b = np.array(b, dtype=float)
        self.sense = sense.strip().lower()
        self.verbose = verbose
        self.tol = tol

        if self.sense not in {"max", "min"}:
            raise ValueError("sense must be 'max' or 'min'.")

        if self.A.ndim != 2:
            raise ValueError("Constraint matrix A must be 2-dimensional.")

        m, n = self.A.shape
        if len(self.orig_c) != n:
            raise ValueError("Length of c must match number of columns in A.")
        if len(self.signs) != m or len(self.b) != m:
            raise ValueError("Lengths of signs and b must match number of rows in A.")

        for s in self.signs:
            if s not in {"<=", ">=", "="}:
                raise ValueError(f"Unsupported constraint operator: {s}")

        self.num_vars = n
        if var_names is not None:
            if len(var_names) != n:
                raise ValueError("Length of var_names must match number of variables.")
            self.var_names = list(var_names)
        else:
            self.var_names = [f"x{j + 1}" for j in range(n)]

    def _prepare_standard_form(
        self,
    ) -> Tuple[np.ndarray, np.ndarray, List[str], List[int], List[int]]:
        """Converts constraints into standard form with slack, surplus, and artificial variables."""
        A = self.A.copy()
        b = self.b.copy()
        signs = list(self.signs)
        m, n = A.shape

        # 1. Ensure non-negative RHS (b >= 0)
        for i in range(m):
            if b[i] < -self.tol:
                b[i] *= -1.0
                A[i] *= -1.0
                if signs[i] == "<=":
                    signs[i] = ">="
                elif signs[i] == ">=":
                    signs[i] = "<="
            elif abs(b[i]) <= self.tol:
                b[i] = 0.0

        # 2. Add slack, surplus, and artificial variables
        extra_cols: List[np.ndarray] = []
        col_names = list(self.var_names)
        basis: List[int] = []
        art_indices: List[int] = []

        slack_count = 0
        surplus_count = 0
        art_count = 0

        for i, sign in enumerate(signs):
            if sign == "<=":
                slack_count += 1
                col = np.zeros(m)
                col[i] = 1.0
                extra_cols.append(col)
                col_names.append(f"s{slack_count}")
                basis.append(n + len(extra_cols) - 1)

            elif sign == ">=":
                surplus_count += 1
                col_e = np.zeros(m)
                col_e[i] = -1.0
                extra_cols.append(col_e)
                col_names.append(f"e{surplus_count}")

                art_count += 1
                col_a = np.zeros(m)
                col_a[i] = 1.0
                extra_cols.append(col_a)
                art_idx = n + len(extra_cols) - 1
                col_names.append(f"a{art_count}")
                basis.append(art_idx)
                art_indices.append(art_idx)

            elif sign == "=":
                art_count += 1
                col_a = np.zeros(m)
                col_a[i] = 1.0
                extra_cols.append(col_a)
                art_idx = n + len(extra_cols) - 1
                col_names.append(f"a{art_count}")
                basis.append(art_idx)
                art_indices.append(art_idx)

        aug_A = np.column_stack([A] + extra_cols) if extra_cols else A
        return aug_A, b, col_names, basis, art_indices

    def _print_tableau(
        self, tableau: np.ndarray, col_names: List[str], basis: List[int], title: str
    ) -> None:
        if not self.verbose:
            return
        print(f"\n--- {title} ---")
        header = ["Basic"] + col_names + ["RHS"]
        print(" | ".join(f"{h:>8}" for h in header))
        print("-" * (11 * len(header)))
        for i, b_idx in enumerate(basis):
            row_vals = " | ".join(f"{val:8.3f}" for val in tableau[i])
            print(f"{col_names[b_idx]:>8} | {row_vals}")
        obj_vals = " | ".join(f"{val:8.3f}" for val in tableau[-1])
        print(f"{'Obj':>8} | {obj_vals}")

    def _run_simplex(
        self,
        tableau: np.ndarray,
        col_names: List[str],
        basis: List[int],
        phase_name: str,
        max_iter: int = 1000,
    ) -> Tuple[str, np.ndarray, List[int], int]:
        m = len(basis)
        iteration = 0
        self._print_tableau(
            tableau, col_names, basis, f"{phase_name} - Initial Tableau"
        )

        while iteration < max_iter:
            obj_row = tableau[-1, :-1]
            min_val = float(np.min(obj_row))

            # Optimality condition: all reduced costs >= 0
            if min_val >= -self.tol:
                return "OPTIMAL", tableau, basis, iteration

            # Most-negative entering variable selection
            pivot_col = int(np.argmin(obj_row))

            # Minimum ratio test for leaving variable
            ratios: List[Tuple[float, int]] = []
            for i in range(m):
                elem = tableau[i, pivot_col]
                if elem > self.tol:
                    rhs_val = max(0.0, float(tableau[i, -1]))
                    ratios.append((rhs_val / elem, i))

            if not ratios:
                return "UNBOUNDED", tableau, basis, iteration

            _, pivot_row = min(ratios, key=lambda x: x[0])

            # Pivot operation
            pivot_val = tableau[pivot_row, pivot_col]
            tableau[pivot_row] /= pivot_val

            for r in range(m + 1):
                if r != pivot_row:
                    tableau[r] -= tableau[r, pivot_col] * tableau[pivot_row]

            # Clean near-zero floating point noise
            tableau[np.abs(tableau) < 1e-12] = 0.0

            basis[pivot_row] = pivot_col
            iteration += 1
            self._print_tableau(
                tableau, col_names, basis, f"{phase_name} - Iteration {iteration}"
            )

        raise RuntimeError(f"{phase_name} exceeded maximum iterations ({max_iter}).")

    def solve(self) -> Dict[str, Union[str, float, Dict[str, float], np.ndarray, int, None]]:
        """
        Executes Phase I (if needed) and Phase II of the Simplex Method.

        Returns
        -------
        dict
            Contains 'status' ('OPTIMAL', 'INFEASIBLE', or 'UNBOUNDED'),
            'optimal_value', 'solution' (dict mapping variable names to values),
            'solution_vector' (numpy array), 'iterations_phase1', and 'iterations_phase2'.
        """
        aug_A, rhs, col_names, basis, art_indices = self._prepare_standard_form()
        _, total_vars = aug_A.shape
        iter_p1 = 0
        iter_p2 = 0

        # ================= PHASE I =================
        if art_indices:
            # Auxiliary objective: Minimize W = sum(a_i) <=> Maximize W' = -sum(a_i)
            obj_phase1 = np.zeros(total_vars + 1)
            for idx in art_indices:
                obj_phase1[idx] = 1.0

            tableau = np.vstack([np.column_stack([aug_A, rhs]), obj_phase1])

            # Zero out artificial variables in the Phase I objective row
            for i, b_idx in enumerate(basis):
                if b_idx in art_indices:
                    tableau[-1] -= tableau[i]

            status, tableau, basis, iter_p1 = self._run_simplex(
                tableau, col_names, basis, "Phase I"
            )

            # W_min = -tableau[-1, -1]
            w_min = float(-tableau[-1, -1])
            if w_min > 1e-6:
                if self.verbose:
                    print(
                        f"\nResult: Problem is INFEASIBLE (Phase I W = {w_min:.4f} > 0)."
                    )
                return {
                    "status": "INFEASIBLE",
                    "optimal_value": None,
                    "solution": None,
                    "solution_vector": None,
                    "iterations_phase1": iter_p1,
                    "iterations_phase2": 0,
                }

            # Drive any remaining zero-valued artificial variables out of the basis
            non_art_cols = [c for c in range(total_vars) if c not in art_indices]
            keep_rows: List[int] = []

            for i, b_idx in enumerate(basis):
                if b_idx in art_indices:
                    pivoted = False
                    for c in non_art_cols:
                        if abs(tableau[i, c]) > self.tol:
                            tableau[i] /= tableau[i, c]
                            for r in range(len(basis) + 1):
                                if r != i:
                                    tableau[r] -= tableau[r, c] * tableau[i]
                            basis[i] = c
                            pivoted = True
                            break
                    if pivoted:
                        keep_rows.append(i)
                    # If not pivoted, row is all zeros (redundant constraint) -> drop it
                else:
                    keep_rows.append(i)

            keep_cols = non_art_cols
            old_to_new = {old: new for new, old in enumerate(keep_cols)}

            tableau = tableau[np.ix_(keep_rows + [-1], keep_cols + [total_vars])]
            basis = [old_to_new[basis[i]] for i in keep_rows]
            col_names = [col_names[c] for c in keep_cols]
        else:
            tableau = np.vstack(
                [np.column_stack([aug_A, rhs]), np.zeros(total_vars + 1)]
            )

        # ================= PHASE II =================
        c_eff = self.orig_c if self.sense == "max" else -self.orig_c
        obj_phase2 = np.zeros(len(col_names) + 1)
        obj_phase2[: self.num_vars] = -c_eff
        tableau[-1] = obj_phase2

        # Eliminate basic variables from the Phase II objective row
        for i, b_idx in enumerate(basis):
            coeff = tableau[-1, b_idx]
            if abs(coeff) > self.tol:
                tableau[-1] -= coeff * tableau[i]

        status, tableau, basis, iter_p2 = self._run_simplex(
            tableau, col_names, basis, "Phase II"
        )

        if status == "UNBOUNDED":
            if self.verbose:
                print("\nResult: Problem is UNBOUNDED.")
            return {
                "status": "UNBOUNDED",
                "optimal_value": None,
                "solution": None,
                "solution_vector": None,
                "iterations_phase1": iter_p1,
                "iterations_phase2": iter_p2,
            }

        # Extract optimal solution
        sol_vec = np.zeros(self.num_vars)
        for i, b_idx in enumerate(basis):
            if b_idx < self.num_vars:
                val = float(tableau[i, -1])
                sol_vec[b_idx] = 0.0 if abs(val) < self.tol else val

        opt_z = float(tableau[-1, -1]) if self.sense == "max" else float(-tableau[-1, -1])
        if abs(opt_z) < self.tol:
            opt_z = 0.0

        sol_dict = {self.var_names[j]: float(sol_vec[j]) for j in range(self.num_vars)}

        if self.verbose:
            print("\n=== Optimal Solution ===")
            for name, val in sol_dict.items():
                print(f"{name} = {val:.4f}")
            print(f"Optimal Z = {opt_z:.4f}")

        return {
            "status": "OPTIMAL",
            "optimal_value": opt_z,
            "solution": sol_dict,
            "solution_vector": sol_vec,
            "iterations_phase1": iter_p1,
            "iterations_phase2": iter_p2,
        }


# =====================================================================
# Equation Parser (Text -> Matrix Representation)
# =====================================================================

_TERM_PATTERN = re.compile(
    r"([+-]?)\s*(?:(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)\s*\*?\s*)?([a-zA-Z][a-zA-Z0-9_]*)"
)
_CONST_PATTERN = re.compile(
    r"([+-]?)\s*(\d+(?:\.\d+)?(?:/\d+(?:\.\d+)?)?)(?![a-zA-Z0-9_./])"
)


def _parse_number(num_str: str) -> float:
    if "/" in num_str:
        num, den = num_str.split("/", 1)
        den_val = float(den)
        if den_val == 0:
            raise ValueError(f"Division by zero in coefficient: {num_str}")
        return float(num) / den_val
    return float(num_str)


def _parse_linear_expression(expr: str) -> Tuple[Dict[str, float], float]:
    """
    Parses a linear expression into ({var_name: coefficient}, constant_term).
    Example: '2x1 - x2 + 3.5' -> ({'x1': 2.0, 'x2': -1.0}, 3.5)
    """
    coeffs: Dict[str, float] = {}
    cleaned = expr.strip()
    if not cleaned:
        raise ValueError("Empty expression encountered.")

    spans_to_mask: List[Tuple[int, int]] = []
    for match in _TERM_PATTERN.finditer(cleaned):
        sign_str, num_str, var_name = match.groups()
        sign = -1.0 if sign_str == "-" else 1.0
        val = _parse_number(num_str) if num_str else 1.0
        coeffs[var_name] = coeffs.get(var_name, 0.0) + sign * val
        spans_to_mask.append(match.span())

    chars = list(cleaned)
    for start, end in spans_to_mask:
        for idx in range(start, end):
            chars[idx] = " "
    remainder = "".join(chars)

    constant = 0.0
    const_spans: List[Tuple[int, int]] = []
    for match in _CONST_PATTERN.finditer(remainder):
        sign_str, num_str = match.groups()
        sign = -1.0 if sign_str == "-" else 1.0
        constant += sign * _parse_number(num_str)
        const_spans.append(match.span())

    rem_chars = list(remainder)
    for start, end in const_spans:
        for idx in range(start, end):
            rem_chars[idx] = " "
    leftover = "".join(rem_chars).strip()
    if leftover:
        raise ValueError(f"Invalid syntax in expression '{expr}': unexpected '{leftover}'")

    return coeffs, constant


def _natural_var_key(var_name: str) -> Tuple[str, int]:
    match = re.match(r"^([a-zA-Z_]+)(\d+)$", var_name)
    if match:
        return (match.group(1), int(match.group(2)))
    return (var_name, -1)


def _is_non_negativity_line(line: str) -> bool:
    """Checks if a line is a standard non-negativity declaration like 'x1, x2 >= 0'."""
    match = re.match(
        r"^([a-zA-Z][a-zA-Z0-9_]*(?:\s*,\s*[a-zA-Z][a-zA-Z0-9_]*)*)\s*>=\s*0(?:\.0+)?$",
        line.strip(),
    )
    return bool(match)


def parse_lp_problem(
    problem_text: str, ignore_non_negativity: bool = True
) -> Dict[str, object]:
    """
    Parses a multi-line Linear Programming problem written in plain text.

    Example Input
    -------------
    Minimize Z = 2x1 + 3x2
    Subject to:
    x1 + x2 >= 4
    x1 + 3x2 >= 6
    x1, x2 >= 0
    """
    raw_lines = [line.strip() for line in problem_text.strip().splitlines() if line.strip()]
    if len(raw_lines) < 2:
        raise ValueError("Problem text must include an objective line and at least one constraint.")

    # 1. Parse objective function (first line)
    obj_line = raw_lines[0]
    obj_match = re.match(
        r"^(minimize|minimise|min|maximize|maximise|max)\b\s*:?\s*(.*)$",
        obj_line,
        flags=re.IGNORECASE,
    )
    if not obj_match:
        raise ValueError(
            f"Objective line must start with 'max' or 'min' (got: '{obj_line}')."
        )

    sense_raw, obj_rhs = obj_match.groups()
    sense = "min" if sense_raw.lower().startswith("min") else "max"

    if "=" in obj_rhs:
        _, obj_rhs = obj_rhs.split("=", 1)

    obj_coeffs, obj_const = _parse_linear_expression(obj_rhs)
    if not obj_coeffs:
        raise ValueError("Objective function must contain at least one decision variable.")
    if abs(obj_const) > 1e-12:
        raise ValueError("Constant offsets in the objective function are not supported.")

    # 2. Parse constraints
    parsed_constraints: List[Tuple[Dict[str, float], str, float]] = []
    all_vars = set(obj_coeffs.keys())

    for line in raw_lines[1:]:
        if re.match(r"^(subject\s+to|s\.?\s*t\.?)\s*:?$", line, flags=re.IGNORECASE):
            continue

        line = re.sub(r"^(subject\s+to|s\.?\s*t\.?)\s*:?\s*", "", line, flags=re.IGNORECASE)

        if ignore_non_negativity and _is_non_negativity_line(line):
            for v in re.findall(r"[a-zA-Z][a-zA-Z0-9_]*", line):
                all_vars.add(v)
            continue

        op_match = re.search(r"(<=|>=|=)", line)
        if not op_match:
            raise ValueError(f"Constraint missing operator ('<=', '>=', '='): '{line}'")

        op = op_match.group(1)
        lhs_str, rhs_str = line.split(op, 1)

        lhs_coeffs, lhs_const = _parse_linear_expression(lhs_str)
        rhs_coeffs, rhs_const = _parse_linear_expression(rhs_str)

        net_coeffs: Dict[str, float] = {}
        for v in set(lhs_coeffs.keys()) | set(rhs_coeffs.keys()):
            val = lhs_coeffs.get(v, 0.0) - rhs_coeffs.get(v, 0.0)
            if abs(val) > 1e-12:
                net_coeffs[v] = val
                all_vars.add(v)

        if not net_coeffs:
            raise ValueError(f"Constraint has no variables: '{line}'")

        net_rhs = rhs_const - lhs_const
        parsed_constraints.append((net_coeffs, op, net_rhs))

    if not parsed_constraints:
        raise ValueError("At least one valid constraint is required.")

    var_names = sorted(all_vars, key=_natural_var_key)
    var_to_idx = {v: idx for idx, v in enumerate(var_names)}
    n = len(var_names)

    c = [obj_coeffs.get(v, 0.0) for v in var_names]
    A: List[List[float]] = []
    signs: List[str] = []
    b: List[float] = []

    for net_coeffs, op, net_rhs in parsed_constraints:
        row = [0.0] * n
        for v, val in net_coeffs.items():
            row[var_to_idx[v]] = val
        A.append(row)
        signs.append(op)
        b.append(net_rhs)

    return {
        "c": c,
        "A": A,
        "signs": signs,
        "b": b,
        "sense": sense,
        "var_names": var_names,
    }


def solve_from_text(
    problem_text: str, verbose: bool = True, ignore_non_negativity: bool = True
) -> Dict[str, Union[str, float, Dict[str, float], np.ndarray, int, None]]:
    """Parses a text LP problem and solves it using TwoPhaseSimplex."""
    parsed = parse_lp_problem(
        problem_text, ignore_non_negativity=ignore_non_negativity
    )
    solver = TwoPhaseSimplex(
        c=parsed["c"],  # type: ignore[arg-type]
        A=parsed["A"],  # type: ignore[arg-type]
        signs=parsed["signs"],  # type: ignore[arg-type]
        b=parsed["b"],  # type: ignore[arg-type]
        sense=parsed["sense"],  # type: ignore[arg-type]
        var_names=parsed["var_names"],  # type: ignore[arg-type]
        verbose=verbose,
    )
    return solver.solve()


def interactive_cli() -> None:
    """Interactive terminal interface for entering and solving LP problems."""
    print("=== Two-Phase Simplex LP Solver ===")
    print("Enter your LP problem line by line (empty line to solve):")
    print("Example:")
    print("  Minimize Z = 2x1 + 3x2")
    print("  x1 + x2 >= 4")
    print("  x1 + 3x2 >= 6")
    print("-" * 40)

    lines: List[str] = []
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if not line:
            break
        lines.append(line)

    if not lines:
        print("\nNo input entered. Running built-in demo problem...")
        demo = (
            "Minimize Z = 2x1 + 3x2\n"
            "Subject to:\n"
            "x1 + x2 >= 4\n"
            "x1 + 3x2 >= 6\n"
            "x1, x2 >= 0\n"
        )
        solve_from_text(demo, verbose=True)
    else:
        problem_text = "\n".join(lines)
        solve_from_text(problem_text, verbose=True)


if __name__ == "__main__":
    interactive_cli()
