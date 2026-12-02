
import random

# =================================
# CHANGE SETTINGS HERE
# =================================

MODE = "queens"       # "queens" or "schedule"

POPULATION_SIZE = 10
GENERATIONS = 100
MUTATION_RATE = 0.1

# N-Queens settings
N = 4

# Duty Scheduling settings
STAFF = 5
SHIFTS = 7
MAX_SHIFTS = 5
REQUIRED_STAFF = [2, 2, 2, 2, 2, 2, 2]


# =================================
# CREATE INDIVIDUAL
# =================================

def create_individual():

    if MODE == "queens":
        return random.sample(range(N), N)

    else:
        schedule = []

        for _ in range(STAFF):
            total = random.randint(3, MAX_SHIFTS)
            selected = random.sample(range(SHIFTS), total)

            row = [0] * SHIFTS

            for shift in selected:
                row[shift] = 1

            schedule.append(row)

        return schedule


# =================================
# FITNESS FUNCTION
# =================================

def fitness(individual):

    if MODE == "queens":

        score = 0

        for i in range(N):
            for j in range(i + 1, N):

                if abs(individual[i] - individual[j]) != abs(i - j):
                    score += 1

        return score

    else:

        penalty = 0

        # Check staff coverage
        for shift in range(SHIFTS):

            assigned = sum(
                individual[staff][shift]
                for staff in range(STAFF)
            )

            if assigned < REQUIRED_STAFF[shift]:
                penalty += (REQUIRED_STAFF[shift] - assigned) * 10

        # Check consecutive shifts
        for staff in range(STAFF):

            for shift in range(SHIFTS - 1):

                if (individual[staff][shift] == 1 and
                    individual[staff][shift + 1] == 1):

                    penalty += 5

        return penalty


# =================================
# SELECTION
# =================================

def selection(population):

    if MODE == "queens":
        population.sort(key=fitness, reverse=True)

    else:
        population.sort(key=fitness)

    return population[:POPULATION_SIZE // 2]


# =================================
# CROSSOVER
# =================================

def crossover(parent1, parent2):

    if MODE == "queens":

        start, end = sorted(random.sample(range(N), 2))

        child = [-1] * N

        child[start:end + 1] = parent1[start:end + 1]

        remaining = [
            gene for gene in parent2 if gene not in child
        ]

        index = 0

        for i in range(N):

            if child[i] == -1:
                child[i] = remaining[index]
                index += 1

        return child

    else:

        point = random.randint(1, SHIFTS - 1)

        child = []

        for staff in range(STAFF):

            row = (
                parent1[staff][:point] +
                parent2[staff][point:]
            )

            child.append(row)

        return child


# =================================
# MUTATION
# =================================

def mutation(individual):

    if random.random() < MUTATION_RATE:

        if MODE == "queens":

            i, j = random.sample(range(N), 2)

            individual[i], individual[j] = (
                individual[j], individual[i]
            )

        else:

            staff = random.randint(0, STAFF - 1)

            i, j = random.sample(range(SHIFTS), 2)

            individual[staff][i], individual[staff][j] = (
                individual[staff][j],
                individual[staff][i]
            )

    return individual


# =================================
# GENETIC ALGORITHM
# =================================

def genetic_algorithm():

    population = [
        create_individual()
        for _ in range(POPULATION_SIZE)
    ]

    for generation in range(GENERATIONS):

        if MODE == "queens":
            best = max(population, key=fitness)
            target = N * (N - 1) // 2

            if fitness(best) == target:
                break

        else:
            best = min(population, key=fitness)

            if fitness(best) == 0:
                break

        parents = selection(population)

        new_population = [best]

        while len(new_population) < POPULATION_SIZE:

            p1, p2 = random.sample(parents, 2)

            child = crossover(p1, p2)

            child = mutation(child)

            new_population.append(child)

        population = new_population

        print("Generation:", generation + 1)
        print("Best Fitness/Penalty:", fitness(best))

    # Final result
    if MODE == "queens":
        best = max(population, key=fitness)
    else:
        best = min(population, key=fitness)

    print("\nFinal Solution:")
    print(best)

    print("Final Fitness/Penalty:", fitness(best))


# RUN
genetic_algorithm()
