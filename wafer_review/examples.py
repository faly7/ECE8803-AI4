import numpy as np

EXAMPLES = ("Edge ring", "Center and scratch", "Sparse failures")


def illustrative_map(name):
    if name not in EXAMPLES:
        raise ValueError("Select one of the available examples.")
    y, x = np.indices((52, 52)) - 25.5
    radius = np.hypot(x, y)
    die = radius <= 25
    rng = np.random.default_rng(8803)
    fail = rng.random(die.shape) < 0.012
    if name == "Edge ring":
        fail |= (radius > 20) & (radius < 24)
    elif name == "Center and scratch":
        fail |= (radius < 8) | (np.abs(y - 0.45 * x - 4) < 1.25)
    return np.where(die, 1 + fail.astype(int), 0).astype(np.uint8)
