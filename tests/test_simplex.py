
from core.problem import LinearProgrammingProblem
from from_scratch.simplex import solve_simplex


def display_result(title, result, num_variables=2, num_constraints=2):
    print("\n" + "=" * 75)
    print(f"                         {title}")
    print("=" * 75)

    print(f"\nStatus          : {result['status']}")

    if result["status"] == "optimal":
        print(f"Objective Value : {result['objective_value']}")
        print(f"Variables       : {result['variables']}")

        print("\nFinal Tableau:")
        print("-" * 75)

        headers = (
            [f"x{i+1}" for i in range(num_variables)]
            + [f"s{i+1}" for i in range(num_constraints)]
            + ["RHS"]
        )

        print(" | ".join(f"{name:^10}" for name in headers))
        print("-" * 75)

        for row in result["final_tableau"]:
            print(" | ".join(f"{value:^10.2f}" for value in row))

        print("-" * 75)


# ==================== MAXIMIZATION ====================

max_problem = LinearProgrammingProblem(
    c=[3, 5],
    A=[[1, 1], [2, 3]],
    b=[10, 15],
    constraints=["<=", "<="],
    direction="max"
)

max_result = solve_simplex(max_problem)

display_result("SIMPLEX - MAXIMIZATION", max_result)


# ==================== MINIMIZATION ====================

min_problem = LinearProgrammingProblem(
    c=[2, 3],
    A=[[1, 1], [1, 2]],
    b=[4, 6],
    constraints=[">=", ">="],
    direction="min"
)

min_result = solve_simplex(min_problem)

display_result("SIMPLEX - MINIMIZATION", min_result)


# ==================== INFEASIBLE ====================

infeasible_problem = LinearProgrammingProblem(
    c=[1],
    A=[[1], [1]],
    b=[2, 1],
    constraints=[">=", "<="],
    direction="max"
)

infeasible_result = solve_simplex(infeasible_problem)

display_result(
    "SIMPLEX - INFEASIBLE",
    infeasible_result,
    num_variables=1,
    num_constraints=2
)
