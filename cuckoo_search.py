"""Cuckoo search for binary threshold segmentation of a grayscale image."""

from math import gamma, pi, sin
from random import Random


IMAGE = (
    (20, 24, 22, 29, 31, 177, 185, 192, 204, 211),
    (23, 26, 32, 28, 170, 181, 197, 205, 215, 219),
    (21, 25, 30, 158, 173, 187, 202, 207, 214, 222),
    (19, 27, 153, 161, 178, 193, 199, 209, 220, 227),
    (24, 28, 31, 155, 172, 186, 200, 208, 218, 225),
    (22, 26, 29, 34, 169, 183, 195, 206, 212, 219),
)


def find_threshold(image, seed=42):
    rng = Random(seed)
    pixels = [pixel for row in image for pixel in row]
    lower, upper = min(pixels), max(pixels) - 1
    if lower > upper:
        raise ValueError("The image needs at least two distinct intensities.")
    cost_cache = {}

    def cost(threshold):
        if threshold not in cost_cache:
            dark = [pixel for pixel in pixels if pixel <= threshold]
            bright = [pixel for pixel in pixels if pixel > threshold]
            dark_mean = sum(dark) / len(dark)
            bright_mean = sum(bright) / len(bright)
            cost_cache[threshold] = (sum((pixel - dark_mean) ** 2 for pixel in dark)
                                     + sum((pixel - bright_mean) ** 2 for pixel in bright))
        return cost_cache[threshold]

    beta = 1.5
    sigma = (gamma(1 + beta) * sin(pi * beta / 2)
             / (gamma((1 + beta) / 2) * beta * 2 ** ((beta - 1) / 2))) ** (1 / beta)
    nests = [rng.randint(lower, upper) for _ in range(18)]
    abandon_count = int(0.25 * len(nests))
    best = min(nests, key=cost)
    for _ in range(65):
        for nest in nests.copy():
            denominator = max(abs(rng.gauss(0, 1)), 1e-12) ** (1 / beta)
            levy_step = rng.gauss(0, sigma) / denominator
            candidate = max(lower, min(upper, round(nest + 8 * levy_step)))
            index = rng.randrange(len(nests))
            if cost(candidate) < cost(nests[index]):
                nests[index] = candidate
        best = min([best, *nests], key=cost)
        nests.sort(key=cost)
        nests[-abandon_count:] = [rng.randint(lower, upper) for _ in range(abandon_count)]
        best = min([best, *nests], key=cost)
    return best, cost(best)


def main():
    threshold, cost = find_threshold(IMAGE)
    print("Cuckoo Search | Image threshold segmentation")
    print(f"Image: {len(IMAGE)} rows x {len(IMAGE[0])} columns    Seed: 42")
    print(f"Best threshold: {threshold}")
    print(f"Within-group squared error: {cost:.2f}")
    print("Segmented image (0 = dark, 1 = bright)")
    for row in IMAGE:
        print(" ".join(str(int(pixel > threshold)) for pixel in row))


if __name__ == "__main__":
    main()
