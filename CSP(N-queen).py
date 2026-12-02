from ortools.sat.python import cp_model

model = cp_model.CpModel()

board_size = 8

queens = [
    model.NewIntVar(0, board_size - 1, f"x_{i}")
    for i in range(board_size)
]

# All rows must be different
model.AddAllDifferent(queens)

# Diagonal constraints
model.AddAllDifferent(
    queens[i] + i for i in range(board_size)
)

model.AddAllDifferent(
    queens[i] - i for i in range(board_size)
)

solver = cp_model.CpSolver()

status = solver.Solve(model)

if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
    print("Solution Found")

    for i in range(board_size):
        for j in range(board_size):
            if solver.Value(queens[j]) == i:
                print("Q", end=" ")
            else:
                print("_", end=" ")
        print()

else:
    print("No solution found")