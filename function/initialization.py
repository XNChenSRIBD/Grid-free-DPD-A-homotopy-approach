"""Area-uniform random positions inside the receiver convex hull."""

import numpy as np


def sample_uniform_hull(sensors, rng):
    """Sample one position; receivers follow their existing convex-hull order."""
    polygon = np.asarray(sensors, dtype=float)
    triangles = np.asarray([
        [polygon[0], polygon[index], polygon[index + 1]]
        for index in range(1, len(polygon) - 1)
    ])
    first = triangles[:, 1] - triangles[:, 0]
    second = triangles[:, 2] - triangles[:, 0]
    areas = np.abs(first[:, 0] * second[:, 1] - first[:, 1] * second[:, 0]) / 2.
    triangle = triangles[rng.choice(len(triangles), p=areas / areas.sum())]
    u, v = rng.random(2)
    root = np.sqrt(u)
    return ((1. - root) * triangle[0]
            + root * (1. - v) * triangle[1] + root * v * triangle[2])
