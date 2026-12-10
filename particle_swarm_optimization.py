"""Binary particle swarm optimization for feature selection."""

from itertools import product
from math import exp
from random import Random


FEATURES = ("Signal A", "Signal B", "Noise C", "Noise D", "Noise E", "Noise F")


def demo_dataset():
    # Split by noise parity so validation has unseen rows and all four signal pairs.
    train, validation = [], []
    for row in product((0, 1), repeat=len(FEATURES)):
        partition = validation if sum(row[2:]) % 2 else train
        partition.append((row, row[0] ^ row[1]))
    return train, validation


def validation_accuracy(mask, train, validation):
    # Fit a lookup classifier using the selected columns and majority labels.
    selected = [index for index, bit in enumerate(mask) if bit]
    label_counts = {}
    for row, label in train:
        pattern = tuple(row[index] for index in selected)
        counts = label_counts.setdefault(pattern, [0, 0])
        counts[label] += 1
    default = int(sum(label for _, label in train) > len(train) / 2)
    correct = 0
    for row, label in validation:
        pattern = tuple(row[index] for index in selected)
        counts = label_counts.get(pattern)
        prediction = default if counts is None else int(counts[1] > counts[0])
        correct += prediction == label
    return correct / len(validation)


def select_features(train, validation, seed=42):
    rng = Random(seed)
    feature_count = len(train[0][0])
    fitness_cache = {}

    def fitness(mask):
        if mask not in fitness_cache:
            fitness_cache[mask] = (validation_accuracy(mask, train, validation)
                                   - 0.02 * sum(mask) / feature_count)
        return fitness_cache[mask]

    swarm_size = 24
    positions = [tuple(rng.randrange(2) for _ in range(feature_count))
                 for _ in range(swarm_size)]
    velocities = [[rng.uniform(-1, 1) for _ in range(feature_count)]
                  for _ in range(swarm_size)]
    personal_bests = positions.copy()
    global_best = max(personal_bests, key=fitness)
    for _ in range(50):
        for index, position in enumerate(positions):
            for feature, bit in enumerate(position):
                velocity = (0.7 * velocities[index][feature]
                            + 1.5 * rng.random() * (personal_bests[index][feature] - bit)
                            + 1.5 * rng.random() * (global_best[feature] - bit))
                velocities[index][feature] = velocity
            updated = tuple(int(rng.random() < 1 / (1 + exp(-velocity)))
                            for velocity in velocities[index])
            positions[index] = updated
            if fitness(updated) > fitness(personal_bests[index]):
                personal_bests[index] = updated
        global_best = max(personal_bests, key=fitness)
    return global_best, fitness(global_best)


def main():
    train, validation = demo_dataset()
    mask, fitness = select_features(train, validation)
    selected = [name for name, bit in zip(FEATURES, mask) if bit]
    print("Binary Particle Swarm Optimization | Feature selection")
    print("Toy dataset: XOR of signals A and B, with four noise features")
    print(f"Training rows: {len(train)}    Validation rows: {len(validation)}    Seed: 42")
    print(f"Selected features: {', '.join(selected)}")
    print(f"Binary mask: {' '.join(map(str, mask))}")
    print(f"Validation accuracy: {validation_accuracy(mask, train, validation):.1%}")
    print(f"Fitness (accuracy minus feature penalty): {fitness:.6f}")


if __name__ == "__main__":
    main()
