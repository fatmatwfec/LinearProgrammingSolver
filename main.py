
from core.problem import LinearProgrammingProblem
from from_scratch.simplex import solve_simplex
from from_scratch.dual_simplex import solve_dual_simplex
from from_scratch.two_phase import TwoPhaseSimplex

def print_result(title, result, headers):
    print("\n" + "=" * 75)
    print(f"                    {title}")
    print("=" * 75)

    print(f"\nStatus          : {result['status']}")

    if result["status"] == "optimal":
        print(f"Objective Value : {result['objective_value']}")
        print(f"Variables       : {result['variables']}")
        print(f"Iterations      : {result['iterations']}")

        print("\nFinal Tableau:")
        print("-" * 75)

        print(" | ".join(f"{name:^10}" for name in headers))
        print("-" * 75)

        for row in result["final_tableau"]:
            print(" | ".join(f"{value:^10.2f}" for value in row))

        print("-" * 75)


def run_simplex():
    problem = LinearProgrammingProblem(
        c=[3, 5],
        A=[[1, 1], [2, 3]],
        b=[10, 15],
        constraints=["<=", "<="],
        direction="max"
    )

    result = solve_simplex(problem)

    headers = ["x1", "x2", "s1", "s2", "RHS"]

    print_result("SIMPLEX METHOD", result, headers)


def run_dual_simplex():
    tableau = [
        [-1,  0, 1, 0, -2],
        [ 0, -1, 0, 1, -3],
        [ 1,  1, 0, 0,  0]
    ]

    basis = [2, 3]

    result = solve_dual_simplex(tableau, basis)

    headers = ["x1", "x2", "s1", "s2", "RHS"]

    print_result("DUAL SIMPLEX METHOD", result, headers)


def main():
    print("\n" + "=" * 75)
    print("             LINEAR PROGRAMMING SOLVER")
    print("=" * 75)

    print("\n1. Simplex Method")
    print("2. Dual Simplex Method")
    print("3. Run Both Methods")

    choice = input("\nChoose an option: ")

    if choice == "1":
        run_simplex()

    elif choice == "2":
        run_dual_simplex()

    elif choice == "3":
        run_simplex()
        run_dual_simplex()

    else:
        print("\nInvalid choice!")


if __name__ == "__main__":
    main()
