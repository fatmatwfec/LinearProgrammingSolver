
from from_scratch.cutting_plane import GomoryCuttingPlane


def display_result(title, result):

    print("\n" + "=" * 75)
    print(f"                 {title}")
    print("=" * 75)

    print(f"\nStatus          : {result['status']}")

    if result["status"] == "optimal":

        print(f"Objective Value : {result['objective_value']}")
        print(f"Variables       : {result['variables']}")
        print(f"Iterations      : {result['iterations']}")
        print(f"Number of Cuts  : {result['cuts']}")

        print("\nFinal Tableau:")
        print("-" * 75)

        for row in result["final_tableau"]:
            print(" | ".join(f"{value:^10.2f}" for value in row))

        print("-" * 75)

    else:
        print(result.get("message", ""))


# =========================
# TEST 1: OPTIMAL SOLUTION
# =========================

# Maximize Z = x1 + x2
#
# Subject to:
# 2x1 + x2 <= 4
# x1 + 2x2 <= 4
#
# x1, x2 >= 0 and INTEGER

c = [1, 1]

A = [
    [2, 1],
    [1, 2]
]

b = [4, 4]

result = GomoryCuttingPlane(c, A, b)

display_result(
    "GOMORY CUTTING PLANE - OPTIMAL",
    result
)

assert result["status"] == "optimal"
assert result["objective_value"] == 2
assert all(result["variables"] == [1, 1])


# =========================
# TEST 2: INTEGER SOLUTION
# ALREADY EXISTS
# =========================

c2 = [3, 2]

A2 = [
    [1, 1],
    [2, 1]
]

b2 = [5, 8]

result2 = GomoryCuttingPlane(c2, A2, b2)

display_result(
    "GOMORY CUTTING PLANE - INTEGER SOLUTION",
    result2
)

assert result2["status"] == "optimal"
assert result2["cuts"] == 0

print("\nAll tests completed.")
