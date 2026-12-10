"""Synchronous cellular updates for planning a path through a robot grid."""

from math import inf


GRID = (
    "S..#....",
    "##.#.##.",
    "...#..#.",
    ".#....#.",
    ".####.#.",
    "......#.",
    ".####...",
    ".......G",
)

OFFSETS = ((-1, 0), (1, 0), (0, -1), (0, 1))


def plan_path(grid, start, goal):
    rows, columns = len(grid), len(grid[0])
    open_cells = {(row, column) for row in range(rows) for column in range(columns)
                  if grid[row][column] != "#"}
    if start not in open_cells or goal not in open_cells:
        raise ValueError("Start and goal must be traversable cells.")

    neighbours = {}
    for row, column in open_cells:
        adjacent = [(row + dr, column + dc) for dr, dc in OFFSETS]
        neighbours[row, column] = [cell for cell in adjacent if cell in open_cells]

    costs = dict.fromkeys(open_cells, inf)
    costs[goal] = 0
    rounds = 0
    while True:
        # Each new state uses only values from the preceding round.
        updated = {cell: min(costs[cell], 1 + min((costs[n] for n in neighbours[cell]),
                                                  default=inf))
                   for cell in costs}
        rounds += 1
        if updated == costs:
            break
        costs = updated

    if costs[start] == inf:
        return [], rounds
    path = [start]
    while path[-1] != goal:
        current = path[-1]
        path.append(min(neighbours[current], key=costs.__getitem__))
    return path, rounds


def main():
    start, goal = (0, 0), (7, 7)
    path, rounds = plan_path(GRID, start, goal)
    print("Parallel Cellular Algorithm | Robot grid path planning")
    print("S = start, G = goal, # = obstacle, * = path")
    route = set(path[1:-1])
    for row, cells in enumerate(GRID):
        print(" ".join("*" if (row, column) in route else cell
                       for column, cell in enumerate(cells)))
    if path:
        print(f"Shortest path length: {len(path) - 1} moves")
    else:
        print("No path found.")
    print(f"Synchronous sweeps to convergence: {rounds}")


if __name__ == "__main__":
    main()
