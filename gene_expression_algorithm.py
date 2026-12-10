"""Simplified gene expression algorithm for quadratic minimization."""

from random import Random


MAX_GENE = 2000


def express(gene):
    return -10 + gene / 100


def objective(x):
    return (x + 1) ** 2


def fitness(gene):
    return 1 / (1 + objective(express(gene)))


def optimize(seed=42):
    rng = Random(seed)
    population = [rng.randint(0, MAX_GENE) for _ in range(24)]
    best = max(population, key=fitness)
    for _ in range(90):
        next_population = [best]
        while len(next_population) < len(population):
            parent = max(rng.sample(population, 3), key=fitness)
            child = parent
            if rng.random() < 0.8:
                other = max(rng.sample(population, 3), key=fitness)
                split = 10 ** rng.randrange(1, 4)
                child = (parent // split) * split + other % split
            if rng.random() < 0.35:
                child += rng.choice((-100, -10, -1, 1, 10, 100))
            next_population.append(max(0, min(MAX_GENE, child)))
        population = next_population
        best = max(population, key=fitness)
    return best


def main():
    gene = optimize()
    x = express(gene)
    print("Gene Expression Algorithm | Quadratic optimization")
    print("Objective: minimize f(x) = x^2 + 2x + 1")
    print("Gene expression: x = -10 + gene / 100    Seed: 42")
    print(f"Best encoded gene: {gene}")
    print(f"Best expressed x: {x:.2f}")
    print(f"Objective value: {objective(x):.4f}")
    print(f"Fitness: {fitness(gene):.6f}")


if __name__ == "__main__":
    main()
