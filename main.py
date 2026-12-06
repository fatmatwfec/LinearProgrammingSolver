
from core.problem import LinearProgrammingProblem
from from_scratch.simplex import solve_simplex
from from_scratch.dual_simplex import solve_dual_simplex
from from_scratch.two_phase import TwoPhaseSimplex
from from_scratch.cutting_plane import GomoryCuttingPlane

problem = LinearProgrammingProblem(
    c=[3,5,0],
    A=[[1,1,1],[2,3,0]],
    b=[10,15],
    constraints=["<=","<="],
    direction="max"
)
print(problem.validate())
print(problem)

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

def run_Two_phases():
    print("\n" + "=" * 75)
    print("                    TWO-PHASE SIMPLEX METHOD")
    print("=" * 75)

    solver = TwoPhaseSimplex(
        c=problem.c,
        A=problem.A,
        signs=problem.constraints,
        b=problem.b,
        sense=problem.direction,
        verbose=True,
    )
    result = solver.solve()

    print("-" * 75)
    print(f"Status          : {result['status']}")
    print("=" * 75)

    return result

def run_simplex():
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
def run_cutting_plane():

    result = GomoryCuttingPlane(
        c=problem.c,
        A=problem.A,
        b=problem.b
    )

    print("\n" + "=" * 75)
    print("          GOMORY CUTTING PLANE METHOD")
    print("=" * 75)

    print("Status:", result["status"])

    if result["status"] == "optimal":
        print("Objective Value:", result["objective_value"])
        print("Variables:", result["variables"])
        print("Iterations:", result["iterations"])
        print("Cuts:", result["cuts"])


def main():
    print("\n" + "=" * 75)
    print("             LINEAR PROGRAMMING SOLVER")
    print("=" * 75)

    print("\n1. Simplex Method")
    print("2. Dual Simplex Method")
    print("3. Run Both Methods")
    print("4. Two-Phases Simplex Method")
    print("5. Gomory Cutting Plane Method")

    choice = input("\nChoose an option: ")

    if choice == "1":
        run_simplex()

    elif choice == "2":
        run_dual_simplex()

    elif choice == "3":
        run_simplex()
        run_dual_simplex()

    elif choice == "4":
        run_Two_phases()

    elif choice == "5":
        run_cutting_plane()

    else:
        print("\nInvalid choice!")


if __name__ == "__main__":
    main()

