import numpy as np
import pytest
from core.problem import LinearProgrammingProblem
from from_scratch.simplex import solve_simplex
from from_scratch.two_phase import TwoPhaseSimplex
from library_solver.scipy_solver import solve_with_scipy
from comparison.compare import compare_solutions
from comparison.result_adapter import adapt_two_phase_result, adapt_dual_simplex_result,solve_integer_with_scipy
from from_scratch.dual_simplex import solve_dual_simplex
from from_scratch.cutting_plane import GomoryCuttingPlane

def run_comparison(manual_result, library_result):
    comparison = compare_solutions(manual_result,library_result)
    assert comparison["status_match"], comparison
    assert comparison["objective_match"], comparison
    assert comparison["all_match"], comparison

def test_simplex_comparison():
    problem = LinearProgrammingProblem(
        c=[3, 5],
        A=[
            [1, 0],
            [0, 2],
            [3, 2]
        ],
        b=[4, 12, 18],
        constraints=["<=", "<=", "<="],
        direction="max"
    )
    manual_result = solve_simplex(problem)
    library_result = solve_with_scipy(problem,method="highs")

    run_comparison(manual_result, library_result)

def test_two_phase_comparison():
    problem = LinearProgrammingProblem(
        c=[2, 3],
        A=[
            [1, 1],
            [1, 3]
        ],
        b=[4, 6],
        constraints=[">=", ">="],
        direction="min"
    )
    solver = TwoPhaseSimplex(
        c=problem.c,
        A=problem.A,
        signs=problem.constraints,
        b=problem.b,
        sense=problem.direction,
        verbose=False
    )
    raw_manual_result = solver.solve()
    manual_result = adapt_two_phase_result(raw_manual_result)
    library_result = solve_with_scipy(problem,method="highs")

    run_comparison(manual_result, library_result)

def test_dual_simplex_comparison():
    problem = LinearProgrammingProblem(
        c=[1],
        A=[
            [1],
            [1]
        ],
        b=[2, 5],
        constraints=[">=", "<="],
        direction="min"
    )
    tableau = np.array([
        [-1, 1, 0, -2],
        [ 1, 0, 1,  5],
        [ 1, 0, 0,  0]
    ], dtype=float)
    basis = [1, 2]
    raw_manual_result = solve_dual_simplex(tableau,basis)
    manual_result = adapt_dual_simplex_result(raw_manual_result,variable_count=len(problem.c))
    library_result = solve_with_scipy(problem,method="highs-ds")
    print("Raw Dual Result:", raw_manual_result)
    print("Library Result:", library_result)
    print("\nManual Result:", manual_result)
    print("\nSciPy Result:", library_result)

    run_comparison(manual_result,library_result)

def test_cutting_plane_comparison():
    c = [3, 2]
    A = [
        [2, 1],
        [1, 2]
    ]
    b = [4, 4]
    problem = LinearProgrammingProblem(
        c=c,
        A=A,
        b=b,
        constraints=["<=", "<="],
        direction="max"
    )
    manual_result = GomoryCuttingPlane(c=c,A=A,b=b)
    library_result = solve_integer_with_scipy(problem)
    print("\nManual Result:", manual_result)
    print("\nSciPy MILP Result:", library_result)

    run_comparison(manual_result,library_result)    