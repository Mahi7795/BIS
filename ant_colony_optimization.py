"""Ant colony optimization for routing through a weighted network."""

from random import Random


LINKS = (
    ("A", "B", 2), ("A", "C", 5), ("B", "C", 1), ("B", "D", 4),
    ("C", "D", 1), ("C", "E", 7), ("D", "E", 3), ("D", "F", 5),
    ("E", "F", 1),
)


def find_route(links, start, destination, seed=42):
    if start == destination:
        return [start], 0
    rng = Random(seed)
    network = {}
    pheromone = {}
    for left, right, cost in links:
        network.setdefault(left, {})[right] = cost
        network.setdefault(right, {})[left] = cost
        pheromone[tuple(sorted((left, right)))] = 1.0

    best_path, best_cost = None, float("inf")
    for _ in range(50):
        successful = []
        for _ in range(20):
            path, visited, cost = [start], {start}, 0
            node = start
            while node != destination:
                neighbours = network.get(node, {})
                options = [target for target in neighbours if target not in visited]
                if not options:
                    break
                weights = [pheromone[tuple(sorted((node, target)))] / neighbours[target] ** 2
                           for target in options]
                target = rng.choices(options, weights=weights)[0]
                cost += neighbours[target]
                path.append(target)
                visited.add(target)
                node = target
            if node == destination:
                successful.append((path, cost))
                if cost < best_cost:
                    best_path, best_cost = path, cost

        for link in pheromone:
            pheromone[link] *= 0.7
        for path, cost in successful:
            for left, right in zip(path, path[1:]):
                pheromone[tuple(sorted((left, right)))] += 1 / cost
    return best_path, best_cost


def main():
    path, cost = find_route(LINKS, "A", "F")
    print("Ant Colony Optimization | Network routing")
    print("Source: A    Destination: F    Seed: 42")
    print("Links (cost)")
    for offset in range(0, len(LINKS), 5):
        links = LINKS[offset:offset + 5]
        print("  " + ", ".join(f"{a}-{b} ({d})" for a, b, d in links))
    if path is None:
        print("No route found.")
    else:
        print(f"Best route: {' -> '.join(path)}")
        print(f"Total route cost: {cost}")


if __name__ == "__main__":
    main()
