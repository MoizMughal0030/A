
from ortools.sat.python import cp_model

# Create model
model = cp_model.CpModel()

# Variables and Domains
ali = model.NewIntVar(1, 6, 'Ali')
sara = model.NewIntVar(1, 6, 'Sara')
ahmed = model.NewIntVar(1, 6, 'Ahmed')
zoya = model.NewIntVar(1, 6, 'Zoya')
bilal = model.NewIntVar(2, 6, 'Bilal')
hina = model.NewIntVar(1, 6, 'Hina')

# Constraint 1: All students have different seats
model.AddAllDifferent([ali, sara, ahmed, zoya, bilal, hina])

# Constraint 2: Sara must sit next to Zoya
diff1 = model.NewIntVar(0, 5, 'diff1')
model.AddAbsEquality(diff1, sara - zoya)
model.Add(diff1 == 1)

# Constraint 3: Ali cannot sit next to Ahmed
diff2 = model.NewIntVar(0, 5, 'diff2')
model.AddAbsEquality(diff2, ali - ahmed)
model.Add(diff2 != 1)

# Constraint 4: Bilal must sit on an even seat
model.AddAllowedAssignments([bilal], [(2,), (4,), (6,)])

# Constraint 5: Hina cannot sit on seat 1
model.Add(hina != 1)

# Create solver
solver = cp_model.CpSolver()

# Solve the problem
status = solver.Solve(model)

# Print solution
if status == cp_model.OPTIMAL or status == cp_model.FEASIBLE:
    print("Solution Found")
    print("Ali =", solver.Value(ali))
    print("Sara =", solver.Value(sara))
    print("Ahmed =", solver.Value(ahmed))
    print("Zoya =", solver.Value(zoya))
    print("Bilal =", solver.Value(bilal))
    print("Hina =", solver.Value(hina))
else:
    print("No solution found")
