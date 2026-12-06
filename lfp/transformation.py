from core.problem import LinearProgrammingProblem
from lfp.preprocessing import normalize_constraints

def transform_lfp(problem):
    problem.validate()
    problem = normalize_constraints(problem)
    n=len(problem.numerator)
    new_c=problem.numerator +[problem.alpha]
    new_A=[]

    for i,row in enumerate(problem.A):
        transformed_row=row + [-problem.b[i]]
        new_A.append(transformed_row)

    new_b=[0.0]*len(problem.b) 
    denominator_row=problem.denominator + [problem.beta]
    new_A.append(denominator_row) 
    new_b.append(1.0)
    new_constraints=problem.constraints + ['=']
    transformed_problem=LinearProgrammingProblem(
        c=new_c,
        A=new_A,
        b=new_b,
        constraints=new_constraints,
        direction=problem.direction
    )
    transformed_problem.validate()
    return transformed_problem