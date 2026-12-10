"""Grey wolf optimizer for scheduling jobs on identical machines."""

from random import Random


JOBS = (8, 7, 6, 5, 4, 3, 3, 2, 1)


def decode(position, machine_count):
    return tuple(min(machine_count - 1, int(value * machine_count)) for value in position)


def machine_loads(durations, assignment, machine_count):
    loads = [0] * machine_count
    for duration, machine in zip(durations, assignment):
        loads[machine] += duration
    return loads


def schedule(durations, machine_count, seed=42):
    if machine_count < 1:
        raise ValueError("At least one machine is required.")
    rng = Random(seed)
    wolves = [tuple(rng.random() for _ in durations) for _ in range(32)]

    def makespan(position):
        return max(machine_loads(durations, decode(position, machine_count), machine_count))

    best = min(wolves, key=makespan)
    iterations = 80
    for iteration in range(iterations):
        leaders = sorted(wolves, key=makespan)[:3]
        a = 2 * (1 - iteration / (iterations - 1))
        next_wolves = []
        for wolf in wolves:
            position = []
            for coordinate, value in enumerate(wolf):
                estimates = []
                for leader in leaders:
                    coefficient_a = 2 * a * rng.random() - a
                    coefficient_c = 2 * rng.random()
                    leader_value = leader[coordinate]
                    distance = abs(coefficient_c * leader_value - value)
                    estimates.append(leader_value - coefficient_a * distance)
                position.append(max(0, min(1, sum(estimates) / len(estimates))))
            next_wolves.append(tuple(position))
        wolves = next_wolves
        best = min([best, *wolves], key=makespan)
    return decode(best, machine_count)


def main():
    machine_count = 3
    assignment = schedule(JOBS, machine_count)
    loads = machine_loads(JOBS, assignment, machine_count)
    print("Grey Wolf Optimizer | Job scheduling")
    print(f"Job durations: {', '.join(map(str, JOBS))}")
    print(f"Identical machines: {machine_count}    Seed: 42")
    for machine, load in enumerate(loads):
        jobs = [f"J{index + 1} ({duration})"
                for index, duration in enumerate(JOBS) if assignment[index] == machine]
        print(f"Machine {machine + 1}: {', '.join(jobs)} | Load: {load}")
    print(f"Makespan: {max(loads)} time units")


if __name__ == "__main__":
    main()
