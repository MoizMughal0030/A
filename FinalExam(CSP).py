
from ortools.sat.python import cp_model

# Step 1: Create CSP Model
model = cp_model.CpModel()

# Step 2: Define Variables and Domains
T1 = model.NewIntVar(1, 5, "T1")
T2 = model.NewIntVar(1, 5, "T2")
T3 = model.NewIntVar(1, 5, "T3")
T4 = model.NewIntVar(1, 5, "T4")
T5 = model.NewIntVar(1, 5, "T5")

# Step 3: Define Constraints

# All presentations must have different slots
model.AddAllDifferent([T1, T2, T3, T4, T5])

# T1 and T3 cannot be consecutive
model.Add(T1 + 1 != T3)
model.Add(T3 + 1 != T1)

# T2 must be before T4
model.Add(T2 < T4)

# T5 cannot be in morning slots
model.Add(T5 >= 3)

# T3 must be after T1
model.Add(T3 > T1)

# T4 cannot be in final slot
model.Add(T4 != 5)

# Slot 3 must be assigned to T1 or T2
b1 = model.NewBoolVar("b1")
b2 = model.NewBoolVar("b2")

model.Add(T1 == 3).OnlyEnforceIf(b1)
model.Add(T1 != 3).OnlyEnforceIf(b1.Not())

model.Add(T2 == 3).OnlyEnforceIf(b2)
model.Add(T2 != 3).OnlyEnforceIf(b2.Not())

model.AddBoolOr([b1, b2])

# Step 4: Create Solver
solver = cp_model.CpSolver()

# Step 5: Solve Model
status = solver.Solve(model)

# Step 6: Display Result
if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:

    print("Solution Found")

    print("T1 =", solver.Value(T1))
    print("T2 =", solver.Value(T2))
    print("T3 =", solver.Value(T3))
    print("T4 =", solver.Value(T4))
    print("T5 =", solver.Value(T5))

else:
    print("No Solution Found")
