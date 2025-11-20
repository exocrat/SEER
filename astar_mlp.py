"""A* pathfinding with MLP heuristic and soft consistency repair."""

from numpy.typing import NDArray
from typing import Callable
import heapq
import math

from multi_neural import mlp_heuristic

Point = tuple[int, int]


def euclidean_dist(a: Point, b: Point) -> float:
    """Calculate Euclidean distance."""
    xi, yi = a
    xf, yf = b
    return math.sqrt((xf - xi)**2 + (yf - yi)**2)


def straight_line(start: Point, end: Point) -> list[Point]:
    """Standard Bresenham line."""
    x1, y1 = start
    x2, y2 = end
    dx, dy = x2 - x1, y2 - y1

    y_steep = abs(dy) > abs(dx)
    if y_steep:
        x1, y1 = y1, x1
        x2, y2 = y2, x2

    switched = False
    if x1 > x2:
        x1, x2 = x2, x1
        y1, y2 = y2, y1
        switched = True

    dx, dy = x2 - x1, y2 - y1
    error = dx // 2
    y = y1

    points = []
    y_step = 1 if y1 < y2 else -1

    for x in range(x1, x2 + 1):
        point = (y, x) if y_steep else (x, y)
        points.append(point)

        error -= abs(dy)
        if error < 0:
            y += y_step
            error += dx

    if switched:
        points.reverse()

    return points


def straight_line_alt(start: Point, end: Point):
    """Alternative line bias."""
    x1, y1 = start
    x2, y2 = end

    start_n = (-x1, -y1)
    end_n = (-x2, -y2)
    points_n = straight_line(start_n, end_n)

    return [(-x, -y) for (x, y) in points_n]


def passable_line(segment, motion_map: NDArray[int], motion: int) -> bool:
    """Check if a straight line is traversable."""
    for (x, y) in segment:
        if not (motion & motion_map[y, x]):
            return False
    return True


# Replace to check for standard Euclidean heuristic A*
##def mlp_heuristic(node: Point, goal: Point) -> float:
##    """Replace this with your model inference."""
##    return euclidean_dist(node, goal)


def a_star(start: Point, end: Point, motion_map: NDArray[int], motion: int):
    """A* pathfinding augmented using MLP."""
    bound_y, bound_x = motion_map.shape

    open_heap = []
    heapq.heappush(open_heap, (0.0 + mlp_heuristic(start, end), start))

    dist = {start: 0.0}
    visited = set()

    while open_heap:
        f, current = heapq.heappop(open_heap)

        if current in visited:
            continue
        visited.add(current)

        if current == end:
            print(f"Visited nodes: {len(visited)}")
            return construct_path_backtracking(start, end, dist)

        cx, cy = current
        neighbors = (
            (cx-1, cy), (cx+1, cy), (cx, cy-1), (cx, cy+1),
            (cx-1, cy-1), (cx+1, cy-1), (cx-1, cy+1), (cx+1, cy+1)
        )
        try:
            h_current = mlp_heuristic(current, end)
        except:
            h_current = euclidean_dist(current, end)

        for nb in neighbors:
            nx, ny = nb

            if not (0 <= nx < bound_x and 0 <= ny < bound_y):
                continue
            if not (motion & motion_map[ny, nx]):
                continue
            if nb in visited:
                continue

            move_cost = euclidean_dist(current, nb)
            new_cost = dist[current] + move_cost

            try:
                h_nb = mlp_heuristic(nb, end)
            except:
                h_nb = euclidean_dist(nb, end)

            # Local consistency repair
            if h_current > move_cost + h_nb:
                h_current = move_cost + h_nb


            if nb not in dist or new_cost < dist[nb]:
                dist[nb] = new_cost
                f_nb = new_cost + h_nb
                heapq.heappush(open_heap, (f_nb, nb))

    return []  # no path found


def construct_path_backtracking(
    start: Point, end: Point, dist: dict
) -> list[Point]:
    """Form the path using backtracking."""
    path = [end]
    current = prev = end

    while current != start:
        cx, cy = current
        neighbors = (
            (cx-1, cy), (cx+1, cy), (cx, cy-1), (cx, cy+1),
            (cx-1, cy-1), (cx+1, cy-1), (cx-1, cy+1), (cx+1, cy+1),
        )

        for nb in neighbors:
            if nb not in dist:
                continue
            if dist[nb] < dist[prev]:
                prev = nb

        path.append(prev)
        current = prev

    return path[::-1]


def find_path(start: Point, end: Point, motion_map: NDArray[int], motion: int):
    """Pathfinding wrapper."""

    for line in (straight_line(start, end), straight_line_alt(start, end)):
        if passable_line(line, motion_map, motion):
            return line

    found = a_star(start, end, motion_map, motion)

    if found:
        return found

    return []  # failure
