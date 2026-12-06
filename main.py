from core.problem import LinearProgrammingProblem

problem = LinearProgrammingProblem(
    c=[3,5,0],
    A=[[1,1,1],[2,3,0]],
    b=[10,15],
    constraints=["<=","<="],
    direction="max"
)
print(problem.validate())
print(problem)