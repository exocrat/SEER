"""2D map creation."""

from numpy.typing import NDArray

import numpy as np
import random


def generate_map(seed: int | None, bound_x: int, bound_y: int) -> NDArray[int]:
    """Procedurally generate a 2D maze map."""
    rng = random.Random(seed)
    wall, floor = 0, 1
    maze = np.full((bound_y, bound_x), wall)

    x0 = rng.randrange(1, bound_x, 2)
    y0 = rng.randrange(1, bound_y, 2)
    maze[y0, x0] = floor

    ways = [(-2, 0), (2, 0), (0, -2), (0, 2)]
    stack = [(x0, y0)]

    while stack:
        x, y = stack[-1]
        rng.shuffle(ways)
        for dx, dy in ways:
            nx_, ny_ = x + dx, y + dy
            if (
                0 < nx_ < bound_x
                and 0 < ny_ < bound_y
                and maze[ny_, nx_] == wall
            ):
                maze[y + dy // 2, x + dx // 2] = floor
                maze[ny_, nx_] = floor
                stack.append((nx_, ny_))
                break
        else:
            stack.pop()

    return maze
