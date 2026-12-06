
import pytest

from lfp.lfp_problem import LFPProblem
from lfp.lfp_solver import solve_lfp


def run_lfp(
    numerator,
    denominator,
    A,
    b,
    constraints,
    alpha=0,
    beta=1,
    direction="max"
):
    problem = LFPProblem(
        numerator=numerator,
        denominator=denominator,
        alpha=alpha,
        beta=beta,
        A=A,
        b=b,
        constraints=constraints,
        direction=direction
    )

    return solve_lfp(problem, verbose=False)


# 1. Basic maximization
def test_case_1_maximization():
    result = run_lfp(
        numerator=[1, 2],
        denominator=[1, 1],
        A=[
            [1, 1],
            [1, 0]
        ],
        b=[4, 2],
        constraints=["<=", "<="]
    )

    assert result["status"] == "OPTIMAL"
    assert result["objective_value"] == pytest.approx(1.6)
    assert result["variables"]["x1"] == pytest.approx(0)
    assert result["variables"]["x2"] == pytest.approx(4)


# 2. Minimization
def test_case_2_minimization():
    result = run_lfp(
        numerator=[1],
        denominator=[1],
        alpha=2,
        beta=1,
        A=[[1]],
        b=[4],
        constraints=["<="],
        direction="min"
    )

    assert result["status"] == "OPTIMAL"
    assert result["objective_value"] == pytest.approx(1.2)
    assert result["variables"]["x1"] == pytest.approx(4)


# 3. Greater than or equal constraint
def test_case_3_greater_equal():
    result = run_lfp(
        numerator=[1],
        denominator=[1],
        alpha=2,
        beta=1,
        A=[
            [1],
            [1]
        ],
        b=[2, 4],
        constraints=[">=", "<="]
    )

    assert result["status"] == "OPTIMAL"
    assert result["objective_value"] == pytest.approx(4 / 3)
    assert result["variables"]["x1"] == pytest.approx(2)


# 4. Equality constraint
def test_case_4_equality():
    result = run_lfp(
        numerator=[1],
        denominator=[1],
        alpha=2,
        beta=1,
        A=[[1]],
        b=[3],
        constraints=["="]
    )

    assert result["status"] == "OPTIMAL"
    assert result["objective_value"] == pytest.approx(1.25)
    assert result["variables"]["x1"] == pytest.approx(3)


# 5. Mixed constraints
def test_case_5_mixed_constraints():
    result = run_lfp(
        numerator=[1, 2],
        denominator=[1, 1],
        A=[
            [1, 1],
            [1, 0],
            [0, 1]
        ],
        b=[5, 3, 4],
        constraints=["<=", ">=", "<="]
    )

    assert result["status"] == "OPTIMAL"

    x1 = result["variables"]["x1"]
    x2 = result["variables"]["x2"]

    assert x1 + x2 <= 5 + 1e-6
    assert x1 >= 3 - 1e-6
    assert x2 <= 4 + 1e-6


# 6. Negative RHS
def test_case_6_negative_rhs():
    result = run_lfp(
        numerator=[1],
        denominator=[1],
        alpha=2,
        beta=1,
        A=[[-1]],
        b=[-2],
        constraints=["<="]
    )

    assert result["status"] == "OPTIMAL"
    assert result["variables"]["x1"] == pytest.approx(2)
    assert result["objective_value"] == pytest.approx(4 / 3)


# 7. Infeasible problem
def test_case_7_infeasible():
    result = run_lfp(
        numerator=[1],
        denominator=[1],
        A=[
            [1],
            [1]
        ],
        b=[1, 2],
        constraints=["<=", ">="]
    )

    assert result["status"] == "INFEASIBLE"
    assert result["objective_value"] is None


# 8. Unbounded problem
def test_case_8_unbounded():
    result = run_lfp(
        numerator=[1],
        denominator=[0],
        A=[],
        b=[],
        constraints=[],
        beta=1,
        direction="max"
    )

    assert result["status"] == "UNBOUNDED"


# 9. Single variable
def test_case_9_single_variable():
    result = run_lfp(
        numerator=[2],
        denominator=[1],
        alpha=1,
        beta=2,
        A=[[1]],
        b=[3],
        constraints=["<="]
    )

    assert result["status"] == "OPTIMAL"
    assert result["variables"]["x1"] == pytest.approx(3)
    assert result["objective_value"] == pytest.approx(7 / 5)


# 10. Three variables
def test_case_10_three_variables():
    result = run_lfp(
        numerator=[1, 2, 3],
        denominator=[1, 1, 1],
        A=[
            [1, 1, 1],
            [1, 0, 0],
            [0, 1, 0]
        ],
        b=[6, 2, 3],
        constraints=["<=", "<=", "<="]
    )

    assert result["status"] == "OPTIMAL"

    x1 = result["variables"]["x1"]
    x2 = result["variables"]["x2"]
    x3 = result["variables"]["x3"]

    assert x1 + x2 + x3 <= 6 + 1e-6
    assert x1 <= 2 + 1e-6
    assert x2 <= 3 + 1e-6
    assert result["objective_value"] == pytest.approx(18/7)
