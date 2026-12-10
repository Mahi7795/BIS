"""Genetic algorithm for clustering 2D points."""

from random import Random


POINTS = (
    (1, 2), (2, 1), (2, 2), (2, 3), (3, 2),
    (6, 7), (7, 6), (7, 7), (7, 8), (8, 7),
    (8, 2), (9, 1), (9, 2), (9, 3), (10, 2),
)


def squared_distance(point, centre):
    return sum((a - b) ** 2 for a, b in zip(point, centre))


def cluster_cost(points, centres):
    return sum(min(squared_distance(point, centre) for centre in centres)
               for point in points)


def cluster(points, cluster_count, seed=42):
    rng = Random(seed)
    candidates = tuple(dict.fromkeys(points))
    if not 1 <= cluster_count <= len(candidates):
        raise ValueError("Cluster count must be between 1 and the number of distinct points.")

    def fitness(centres):
        return 1 / (1 + cluster_cost(points, centres))

    population = [tuple(rng.sample(candidates, cluster_count)) for _ in range(30)]
    best = max(population, key=fitness)
    for _ in range(70):
        next_population = [best]
        while len(next_population) < len(population):
            first = max(rng.sample(population, 3), key=fitness)
            second = max(rng.sample(population, 3), key=fitness)
            child = list(first)
            if cluster_count > 1 and rng.random() < 0.85:
                split = rng.randrange(1, cluster_count)
                child = list(dict.fromkeys(first[:split] + second[split:]))
                available = [point for point in candidates if point not in child]
                child.extend(rng.sample(available, cluster_count - len(child)))
            if rng.random() < 0.25:
                available = [point for point in candidates if point not in child]
                if available:
                    child[rng.randrange(cluster_count)] = rng.choice(available)
            next_population.append(tuple(child))
        population = next_population
        best = max(population, key=fitness)

    return tuple(sorted(best))


def main():
    centres = cluster(POINTS, 3)
    cost = cluster_cost(POINTS, centres)
    groups = {centre: [] for centre in centres}
    for point in POINTS:
        nearest = min(centres, key=lambda centre: squared_distance(point, centre))
        groups[nearest].append(point)

    print("Genetic Algorithm | Data-mining clustering")
    print(f"Points: {len(POINTS)}    Clusters: {len(centres)}    Seed: 42")
    for number, (centre, members) in enumerate(groups.items(), 1):
        print(f"Cluster {number}, centre {centre}: {members}")
    print(f"Within-cluster squared distance: {cost}")
    print(f"Fitness: {1 / (1 + cost):.6f}")


if __name__ == "__main__":
    main()
