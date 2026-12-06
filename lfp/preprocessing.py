
from lfp.lfp_problem import LFPProblem


def normalize_constraints(problem):
    problem.validate()

    new_A = []
    new_b = []
    new_constraints = []

    for row, rhs, sign in zip(
        problem.A,
        problem.b,
        problem.constraints
    ):

        if sign == "<=":
            new_A.append(row.copy())
            new_b.append(rhs)
            new_constraints.append("<=")

        elif sign == ">=":
            new_A.append([-value for value in row])
            new_b.append(-rhs)
            new_constraints.append("<=")

        elif sign == "=":
            # First constraint: <=
            new_A.append(row.copy())
            new_b.append(rhs)
            new_constraints.append("<=")

            # Second constraint: >= converted to <=
            new_A.append([-value for value in row])
            new_b.append(-rhs)
            new_constraints.append("<=")

    normalized_problem = LFPProblem(
        numerator=problem.numerator.copy(),
        denominator=problem.denominator.copy(),
        alpha=problem.alpha,
        beta=problem.beta,
        A=new_A,
        b=new_b,
        constraints=new_constraints,
        direction=problem.direction
    )

    normalized_problem.validate()

    return normalized_problem
