"""
Unit & Integration Tests for the Two-Phase Simplex Solver and Equation Parser.
Run with:
    pytest -v test_two_phases.py
or standalone:
    python test_two_phases.py
"""

from pathlib import Path
import sys

import numpy as np

try:
    import pytest
except ImportError:
    pytest = None  # type: ignore[assignment]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from from_scratch.two_phase import TwoPhaseSimplex, parse_lp_problem, solve_from_text

# =====================================================================
# 1. Core Two-Phase Simplex Solver Tests
# =====================================================================


def test_standard_maximization_phase2_only():
    """
    Maximize Z = 3x1 + 5x2
    Subject to:
        x1 <= 4
        2x2 <= 12
        3x1 + 2x2 <= 18
    Optimal: x1 = 2, x2 = 6, Z = 36
    """
    solver = TwoPhaseSimplex(
        c=[3, 5],
        A=[[1, 0], [0, 2], [3, 2]],
        signs=["<=", "<=", "<="],
        b=[4, 12, 18],
        sense="max",
        verbose=False,
    )
    res = solver.solve()

    assert res["status"] == "OPTIMAL"
    assert res["iterations_phase1"] == 0
    assert np.isclose(res["optimal_value"], 36.0)
    assert np.allclose(res["solution_vector"], [2.0, 6.0])


def test_minimization_with_greater_than_constraints():
    """
    Minimize Z = 2x1 + 3x2
    Subject to:
        x1 + x2 >= 4
        x1 + 3x2 >= 6
    Optimal: x1 = 3, x2 = 1, Z = 9
    """
    solver = TwoPhaseSimplex(
        c=[2, 3],
        A=[[1, 1], [1, 3]],
        signs=[">=", ">="],
        b=[4, 6],
        sense="min",
        verbose=False,
    )
    res = solver.solve()

    assert res["status"] == "OPTIMAL"
    assert res["iterations_phase1"] > 0
    assert np.isclose(res["optimal_value"], 9.0)
    assert np.allclose(res["solution_vector"], [3.0, 1.0])


def test_mixed_constraints_equality_and_inequalities():
    """
    Maximize Z = 2x1 + 3x2 + x3
    Subject to:
        x1 + x2 + x3 = 4
        x1 - x2 >= 1
        2x2 + x3 <= 5
    Optimal: x1 = 2.5, x2 = 1.5, x3 = 0.0 -> Z = 9.5
    """
    solver = TwoPhaseSimplex(
        c=[2, 3, 1],
        A=[
            [1, 1, 1],
            [1, -1, 0],
            [0, 2, 1],
        ],
        signs=["=", ">=", "<="],
        b=[4, 1, 5],
        sense="max",
        verbose=False,
    )
    res = solver.solve()

    assert res["status"] == "OPTIMAL"
    assert np.isclose(res["optimal_value"], 9.5)
    assert np.allclose(res["solution_vector"], [2.5, 1.5, 0.0])


def test_negative_rhs_preprocessing():
    """
    Tests automatic negation of negative RHS and flipping inequality operators:
    Minimize Z = x1 + 2x2
    Subject to:
        -x1 - x2 <= -4   (equivalent to x1 + x2 >= 4)
        -2x1 - x2 <= -6  (equivalent to 2x1 + x2 >= 6)
    Optimal: x1 = 4, x2 = 0, Z = 4
    """
    solver = TwoPhaseSimplex(
        c=[1, 2],
        A=[[-1, -1], [-2, -1]],
        signs=["<=", "<="],
        b=[-4, -6],
        sense="min",
        verbose=False,
    )
    res = solver.solve()

    assert res["status"] == "OPTIMAL"
    assert np.isclose(res["optimal_value"], 4.0)
    assert np.allclose(res["solution_vector"], [4.0, 0.0])


def test_infeasible_problem():
    """
    Contradictory constraints:
        x1 + x2 <= 2
        x1 + x2 >= 5
    Must return status == 'INFEASIBLE'.
    """
    solver = TwoPhaseSimplex(
        c=[1, 1],
        A=[[1, 1], [1, 1]],
        signs=["<=", ">="],
        b=[2, 5],
        sense="max",
        verbose=False,
    )
    res = solver.solve()

    assert res["status"] == "INFEASIBLE"
    assert res["optimal_value"] is None
    assert res["solution"] is None


def test_unbounded_problem():
    """
    Maximize Z = x1 + 2x2
    Subject to:
        x1 - x2 >= 1
        -x1 + x2 <= 2
    x1 and x2 can grow infinitely along x1 = x2 + 1 -> UNBOUNDED.
    """
    solver = TwoPhaseSimplex(
        c=[1, 2],
        A=[[1, -1], [-1, 1]],
        signs=[">=", "<="],
        b=[1, 2],
        sense="max",
        verbose=False,
    )
    res = solver.solve()

    assert res["status"] == "UNBOUNDED"
    assert res["optimal_value"] is None
    assert res["solution"] is None


def test_redundant_equality_constraint_degenerate_artificial():
    """
    Tests Phase I -> Phase II transition when a redundant constraint leaves
    a zero-valued artificial variable in the basis at the end of Phase I:
    Maximize Z = 4x1 + 3x2
    Subject to:
        x1 + x2 = 5
        2x1 + 2x2 = 10  (linearly dependent / redundant)
        x1 <= 3
    Optimal: x1 = 3, x2 = 2, Z = 18
    """
    solver = TwoPhaseSimplex(
        c=[4, 3],
        A=[
            [1, 1],
            [2, 2],
            [1, 0],
        ],
        signs=["=", "=", "<="],
        b=[5, 10, 3],
        sense="max",
        verbose=False,
    )
    res = solver.solve()

    assert res["status"] == "OPTIMAL"
    assert np.isclose(res["optimal_value"], 18.0)
    assert np.allclose(res["solution_vector"], [3.0, 2.0])


# =====================================================================
# 2. Equation Parser & Text Solver Tests
# =====================================================================


def test_parse_lp_problem_structure():
    problem = """
    Maximize Z = 3x1 + 5x2 - 2x3
    Subject to:
    x1 + 2x2 <= 10
    -x1 + x3 = 4
    0.5x2 + 1/2 x3 >= 2
    x1, x2, x3 >= 0
    """
    parsed = parse_lp_problem(problem)

    assert parsed["sense"] == "max"
    assert parsed["var_names"] == ["x1", "x2", "x3"]
    assert parsed["c"] == [3.0, 5.0, -2.0]
    assert parsed["signs"] == ["<=", "=", ">="]
    assert parsed["b"] == [10.0, 4.0, 2.0]
    assert np.allclose(
        parsed["A"],
        [
            [1.0, 2.0, 0.0],
            [-1.0, 0.0, 1.0],
            [0.0, 0.5, 0.5],
        ],
    )


def test_parse_variables_and_constants_on_both_sides():
    """
    Tests moving variables from RHS to LHS and constants from LHS to RHS:
    2x + 3y - 10 <= 0  -->  2x + 3y <= 10
    x <= 6 - y         -->  x + y <= 6
    Optimal: x = 5, y = 0, Z = 20
    """
    problem = """
    max 4x + 5y
    2x + 3y - 10 <= 0
    x <= 6 - y
    """
    res = solve_from_text(problem, verbose=False)

    assert res["status"] == "OPTIMAL"
    assert np.isclose(res["optimal_value"], 20.0)
    assert np.isclose(res["solution"]["x"], 5.0)
    assert np.isclose(res["solution"]["y"], 0.0)


def test_solve_from_text_end_to_end():
    problem = """
    Minimize Z = 4x1 + 2x2
    s.t.
    3x1 + x2 >= 27
    x1 + x2 >= 21
    x1 + 2x2 >= 30
    x1, x2 >= 0
    """
    res = solve_from_text(problem, verbose=False)

    assert res["status"] == "OPTIMAL"
    assert np.isclose(res["optimal_value"], 48.0)
    assert np.isclose(res["solution"]["x1"], 3.0)
    assert np.isclose(res["solution"]["x2"], 18.0)


def test_invalid_inputs_raise_value_error():
    def _assert_raises_value_error(fn, *args, **kwargs):
        try:
            fn(*args, **kwargs)
        except ValueError:
            return
        raise AssertionError("Expected ValueError was not raised.")

    # Missing max/min keyword
    _assert_raises_value_error(parse_lp_problem, "Z = 2x1 + 3x2\nx1 + x2 <= 5")

    # Constraint without operator
    _assert_raises_value_error(parse_lp_problem, "max 2x1 + 3x2\nx1 + x2 + 5")

    # Mismatched dimensions in TwoPhaseSimplex
    _assert_raises_value_error(
        TwoPhaseSimplex, c=[1, 2, 3], A=[[1, 1]], signs=["<="], b=[5]
    )


def _run_standalone():
    tests = [
        fn
        for name, fn in globals().items()
        if name.startswith("test_") and callable(fn)
    ]
    for fn in tests:
        fn()
        print(f"PASS: {fn.__name__}")
    print(f"\nAll {len(tests)} tests passed successfully!")


if __name__ == "__main__":
    if pytest is not None:
        raise SystemExit(pytest.main(["-v", __file__]))
    _run_standalone()
