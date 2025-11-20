"""Testing and debugging."""

from __future__ import annotations
from numpy.typing import NDArray
from typing import Callable, TypeVar

import numpy as np
import random

from astar_mlp import find_path
from procgen import generate_map
from profiling import timer, time_info, compile_time

tile_map = generate_map(131072, 256, 256)


@timer
def path_1():
    return find_path((117, 117), (137, 137), tile_map, 0b1)

@timer
def path_2():
    return find_path((1, 1), (25, 25), tile_map, 0b1)

@timer
def path_3():
    return find_path((1, 1), (255, 255), tile_map, 0b1)


functions = [
    path_1,
    path_2,
    path_3,
]

print()
compile_time(functions)
print("Path lengths:")
print(f"  Long: {len(find_path((117, 117), (137, 137), tile_map, 0b1))}")
print(f"  Short: {len(find_path((1, 1), (25, 25), tile_map, 0b1))}")
print(f"  Medium: {len(find_path((1, 1), (255, 255), tile_map, 0b1))}\n")
#time_info(functions)
