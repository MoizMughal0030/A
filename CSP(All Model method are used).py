
from ortools.sat.python import cp_model

# 1. Create Model
model = cp_model.CpModel()

# 2. Integer Variables
x = model.NewIntVar(0, 10, 'x')
y = model.NewIntVar(0, 10, 'y')
z = model.NewIntVar(0, 10, 'z')

# 3. Boolean Variables
b1 = model.NewBoolVar('b1')
b2 = model.NewBoolVar('b2')

# 4. Interval Variables
start = model.NewIntVar(0, 10, 'start')
interval = model.NewFixedSizeIntervalVar(
    start, 5, 'task'
)

optional = model.NewOptionalFixedSizeIntervalVar(
    start, 5, b1, 'optional_task'
)

# 5. Normal Constraints
model.Add(x + y <= 10)

# 6. All Different
model.AddAllDifferent([x, y, z])

# 7. Allowed Assignments
model.AddAllowedAssignments(
    [x, y], [(1, 2), (3, 4)]
)

# 8. Forbidden Assignments
model.AddForbiddenAssignments(
    [x, y], [(1, 1), (2, 2)]
)

# 9. Minimum and Maximum
minimum = model.NewIntVar(0, 10, 'minimum')
maximum = model.NewIntVar(0, 10, 'maximum')

model.AddMinEquality(minimum, [x, y, z])
model.AddMaxEquality(maximum, [x, y, z])

# 10. Division
num = model.NewIntVar(1, 10, 'num')
denom = model.NewIntVar(1, 5, 'denom')
division = model.NewIntVar(0, 10, 'division')

model.AddDivisionEquality(division, num, denom)

# 11. Multiplication
a = model.NewIntVar(1, 5, 'a')
b = model.NewIntVar(1, 5, 'b')
product = model.NewIntVar(1, 25, 'product')

model.AddMultiplicationEquality(product, [a, b])

# 12. Create Solver
solver = cp_model.CpSolver()

# 13. Solve
status = solver.Solve(model)

# 14. Output
if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:

    print("Solution Found")

    print("X =", solver.Value(x))
    print("Y =", solver.Value(y))
    print("Z =", solver.Value(z))

    print("Minimum =", solver.Value(minimum))
    print("Maximum =", solver.Value(maximum))

    print("Division =", solver.Value(division))
    print("Product =", solver.Value(product))

else:
    print("No Solution Found")
