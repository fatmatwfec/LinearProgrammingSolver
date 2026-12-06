from core.problem import LinearProgrammingProblem
from from_scratch.two_phase import TwoPhaseSimplex

problem = LinearProgrammingProblem(
    c=[3,5,0],
    A=[[1,1,1],[2,3,0]],
    b=[10,15],
    constraints=["<=","<="],
    direction="max"
)
print(problem.validate())
print(problem)
solver = TwoPhaseSimplex(
    c=problem.c,
    A=problem.A,
    signs=problem.constraints,
    b=problem.b,
    sense=problem.direction,
)
result = solver.solve()