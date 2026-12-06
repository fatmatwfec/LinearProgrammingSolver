
from from_scratch.dual_simplex import solve_dual_simplex


def display_result(title, result):
    print("\n" + "=" * 75)
    print(f"                         {title}")
    print("=" * 75)

    print(f"\nStatus          : {result['status']}")

    if result["status"] == "optimal":
        print(f"Objective Value : {result['objective_value']}")
        print(f"Variables       : {result['variables']}")
        print(f"Iterations      : {result['iterations']}")

        print("\nFinal Tableau:")
        print("-" * 75)

        headers = ["x1", "x2", "s1", "s2", "RHS"]

        print(" | ".join(f"{name:^10}" for name in headers))
        print("-" * 75)

        for row in result["final_tableau"]:
            print(" | ".join(f"{value:^10.2f}" for value in row))

        print("-" * 75)


# ==================== OPTIMAL ====================

tableau = [
    [-1,  0, 1, 0, -2],
    [ 0, -1, 0, 1, -3],
    [ 1,  1, 0, 0,  0]
]

basis = [2, 3]

result = solve_dual_simplex(tableau, basis)

display_result("DUAL SIMPLEX - OPTIMAL", result)


# ==================== INFEASIBLE ====================

infeasible_tableau = [
    [1, 1, 0, -1],
    [0, 0, 0, 0]
]

infeasible_basis = [0]

infeasible_result = solve_dual_simplex(
    infeasible_tableau,
    infeasible_basis
)

display_result("DUAL SIMPLEX - INFEASIBLE", infeasible_result)
