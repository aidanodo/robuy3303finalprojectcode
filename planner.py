"""
ROB-UY 3303 - Final project: the path planner
Run the unit tests with:   python planner.py

A* on the 2D grid (grid2d.py): 8-connected, octile distance heuristic, then
line-of-sight shortcut smoothing.

A CELL is [i, j]. A PATH is a list of positions [[x, y], ...] in meters,
from the start to the goal. Costs and lengths are in cells inside astar,
in meters everywhere else.
"""
import heapq
import math

import numpy as np

from grid2d import Grid2D

SQRT2 = math.sqrt(2.0)
NEIGHBORS = [(1, 0, 1.0), (-1, 0, 1.0), (0, 1, 1.0), (0, -1, 1.0),
             (1, 1, SQRT2), (1, -1, SQRT2), (-1, 1, SQRT2), (-1, -1, SQRT2)]


def octile(a, b):
    """Length (cells) of the shortest 8-connected path from a to b on an empty grid."""
    di, dj = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(di, dj) + (SQRT2 - 1.0) * min(di, dj)


def astar(blocked, start, goal):
    """A* from the cell start to the cell goal. blocked = 2D boolean array.
    Returns the list of cells [start, ..., goal], or None if there is no path.
    A diagonal move is not allowed between two blocked cells or around the
    corner of one (the robot would cut the corner).
    The start cell may be blocked (the robot stopped close to an obstacle):
    the path leaves it through a free neighbor."""
    ni, nj = blocked.shape
    start, goal = tuple(start), tuple(goal)
    for i, j in (start, goal):
        if not (0 <= i < ni and 0 <= j < nj):
            return None
    grid = blocked.tolist()                 # much faster than numpy indexing in a loop
    if grid[goal[0]][goal[1]]:
        return None
    g = {start: 0.0}
    parent = {start: None}
    closed = set()
    heap = [(octile(start, goal), 0.0, start)]
    while heap:
        _, g_cell, cell = heapq.heappop(heap)
        if cell in closed:
            continue
        closed.add(cell)
        if cell == goal:
            path = []
            while cell is not None:
                path.append(list(cell))
                cell = parent[cell]
            return path[::-1]
        i, j = cell
        for di, dj, cost in NEIGHBORS:
            a, b = i + di, j + dj
            if not (0 <= a < ni and 0 <= b < nj) or grid[a][b]:
                continue
            if di and dj and (grid[a][j] or grid[i][b]):
                continue
            g_new = g_cell + cost
            if g_new < g.get((a, b), math.inf):
                g[(a, b)] = g_new
                parent[(a, b)] = cell
                heapq.heappush(heap, (g_new + octile((a, b), goal), g_new, (a, b)))
    return None


def line_of_sight(grid, P_a, P_b):
    """True if the straight segment from P_a to P_b (m) only crosses free
    cells. Checked every quarter of a cell."""
    length = math.hypot(P_b[0] - P_a[0], P_b[1] - P_a[1])
    n = max(1, int(math.ceil(length / (grid.res / 4.0))))
    for k in range(n + 1):
        s = k / n
        if grid.is_blocked(P_a[0] + s * (P_b[0] - P_a[0]), P_a[1] + s * (P_b[1] - P_a[1])):
            return False
    return True


def smooth_path(grid, path):
    """Shortcut smoothing: from each waypoint, jump to the furthest waypoint
    in line of sight. Returns a shorter list of waypoints."""
    if len(path) <= 2:
        return [list(p) for p in path]
    out = [list(path[0])]
    k = 0
    while k < len(path) - 1:
        m = len(path) - 1
        while m > k + 1 and not line_of_sight(grid, path[k], path[m]):
            m -= 1
        out.append(list(path[m]))
        k = m
    return out


def path_length(path):
    """Length (m) of a path."""
    return sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(path[:-1], path[1:]))


def escape_cells(grid, start):
    """The robot stands in a blocked cell, e.g. it stopped close to a new
    obstacle and is inside its grown zone. Returns the shortest list of
    cells [start, ..., first free cell] that only crosses SOFT cells: known
    free, but too close to an obstacle. Never through an obstacle cell or
    an unknown cell. None if there is no way out."""
    hard = grid.obstacle | grid.extra_obstacle
    soft = grid.blocked & (grid.known_free | grid.forced_free) & ~hard
    start = tuple(start)
    parent = {start: None}
    queue = [start]
    for cell in queue:                              # breadth first: the list grows while we read it
        i, j = cell
        if not grid.blocked[i, j]:
            out = []
            while cell is not None:
                out.append(list(cell))
                cell = parent[cell]
            return out[::-1]
        for di, dj, _ in NEIGHBORS:
            a, b = i + di, j + dj
            if not grid.in_bounds(a, b) or (a, b) in parent or hard[a, b]:
                continue
            if di and dj and (hard[a, j] or hard[i, b]):
                continue
            if soft[a, b] or not grid.blocked[a, b]:
                parent[(a, b)] = cell
                queue.append((a, b))
    return None


def plan_path(grid, P_start, P_goal, smooth=True):
    """Path from the position P_start = [x, y] to P_goal = [x, y] (m).
    Returns the waypoints [[x, y], ...]: the first is P_start, the others
    are cell centers (the last one is the center of the goal cell).
    None if there is no path.
    If the robot is in a blocked cell, the path first leaves the blocked
    zone by the shortest way (escape_cells)."""
    start, goal = grid.cell_of(*P_start[:2]), grid.cell_of(*P_goal[:2])
    escape = []
    if grid.in_bounds(*start) and grid.blocked[start[0], start[1]]:
        escape = escape_cells(grid, start) or [start]
        start = escape[-1]
    cells = astar(grid.blocked, start, goal)
    if cells is None:
        return None
    cells = escape[:-1] + cells
    path = [list(P_start[:2])] + [grid.center_of(i, j) for i, j in cells[1:]]
    return smooth_path(grid, path) if smooth else path


# =====================================================================
# UNIT TESTS - on hand-made maps
# =====================================================================
def make_grid(rows):
    """A Grid2D from a drawing: '#' = blocked, '.' = free. The first string
    is the TOP row (largest y), each character is one 0.10 m cell."""
    ni, nj = len(rows[0]), len(rows)
    grid = Grid2D(lo=(0.0, 0.0), shape=(ni, nj), res=0.10)
    for r, row in enumerate(rows):
        for i, ch in enumerate(row):
            grid.blocked[i, nj - 1 - r] = (ch == "#")
    return grid


WALL_WITH_GAP = make_grid([
    "............",
    "............",
    ".....#......",
    ".....#......",
    ".....#......",
    ".....#......",
    ".....#......",
    ".....#......",
    ".....#......",
    ".....#......",
])
CLOSED_WALL = make_grid([
    ".....#......",
    ".....#......",
    ".....#......",
    ".....#......",
])


def path_is_free(grid, path):
    return all(line_of_sight(grid, a, b) for a, b in zip(path[:-1], path[1:]))


def unit_test_1():
    """Empty grid: the A* path has the octile length."""
    blocked = np.zeros((20, 20), dtype=bool)
    cells = astar(blocked, [2, 3], [17, 9])
    cost = sum(math.hypot(b[0] - a[0], b[1] - a[1]) for a, b in zip(cells[:-1], cells[1:]))
    return cells[0] == [2, 3] and cells[-1] == [17, 9] and abs(cost - octile([2, 3], [17, 9])) < 1e-9


def unit_test_2():
    """Wall with a gap at the top: the path goes over the wall, through
    free cells only, and never cuts the corner of the wall."""
    grid = WALL_WITH_GAP
    path = plan_path(grid, [0.25, 0.15], [1.05, 0.15], smooth=False)
    if path is None:
        return False
    ok = path[0] == [0.25, 0.15] and np.allclose(path[-1], [1.05, 0.15])
    ok &= not any(grid.is_blocked(x, y) for x, y in path)
    ok &= max(y for _, y in path) > 0.8                     # over the wall (top at y = 0.8)
    ok &= path_is_free(grid, path)                          # no corner cut
    return bool(ok)


def unit_test_3():
    """Smoothing: fewer waypoints, not longer, still free, same ends."""
    grid = WALL_WITH_GAP
    raw = plan_path(grid, [0.25, 0.15], [1.05, 0.15], smooth=False)
    smooth = plan_path(grid, [0.25, 0.15], [1.05, 0.15])
    ok = len(smooth) < len(raw) and path_length(smooth) <= path_length(raw) + 1e-9
    ok &= path_is_free(grid, smooth) and smooth[0] == raw[0] and smooth[-1] == raw[-1]
    return bool(ok)


def unit_test_4():
    """No path: closed wall, blocked goal, goal outside the grid."""
    ok = plan_path(CLOSED_WALL, [0.25, 0.15], [1.05, 0.15]) is None
    ok &= plan_path(WALL_WITH_GAP, [0.25, 0.15], [0.55, 0.15]) is None
    ok &= plan_path(WALL_WITH_GAP, [0.25, 0.15], [5.0, 0.15]) is None
    return bool(ok)


def unit_test_5():
    """Blocked start cell (robot stopped next to an obstacle): a path is
    still found."""
    grid = WALL_WITH_GAP
    path = plan_path(grid, [0.55, 0.15], [1.05, 0.15])
    return path is not None and np.allclose(path[-1], [1.05, 0.15])


def unit_test_6():
    """Robot deep inside the grown zone of a new obstacle: the path first
    leaves the zone, away from the obstacle, and never crosses it."""
    grid = Grid2D(lo=(0.0, 0.0), shape=(30, 30), res=0.10, inflate_m=0.30)
    grid.forced_free[:] = True
    grid.add_obstacle_points([[1.55, 1.55]])
    start = [1.35, 1.55]                                    # 2 cells from the obstacle, all neighbors blocked
    i, j = grid.cell_of(*start)
    ok = bool(np.all(grid.blocked[i - 1:i + 2, j - 1:j + 2]))
    path = plan_path(grid, start, [2.55, 1.55], smooth=False)
    if path is None:
        return False
    ok &= np.allclose(path[-1], [2.55, 1.55]) and path[1][0] < start[0]     # first step: away from the obstacle
    ok &= all(math.hypot(x - 1.55, y - 1.55) > 0.15 for x, y in path)
    return bool(ok)


def run_unit_tests(plot=False):
    tests = [unit_test_1, unit_test_2, unit_test_3, unit_test_4, unit_test_5, unit_test_6]
    n_passed = 0
    for test in tests:
        passed = test()
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    if plot:
        plot_path(WALL_WITH_GAP, plan_path(WALL_WITH_GAP, [0.25, 0.15], [1.05, 0.15], smooth=False),
                  plan_path(WALL_WITH_GAP, [0.25, 0.15], [1.05, 0.15]))
    return n_passed == len(tests)


def plot_path(grid, raw, smooth):
    """The grid (blocked = dark), the A* path (blue) and the smoothed path (red)."""
    import matplotlib.pyplot as plt
    extent = [grid.lo[0], grid.lo[0] + grid.shape[0] * grid.res,
              grid.lo[1], grid.lo[1] + grid.shape[1] * grid.res]
    plt.imshow(grid.blocked.T, origin="lower", extent=extent, cmap="Greys", vmax=2)
    if raw:
        plt.plot([p[0] for p in raw], [p[1] for p in raw], "b.-", label="A*")
    if smooth:
        plt.plot([p[0] for p in smooth], [p[1] for p in smooth], "ro-", label="smoothed")
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend()
    plt.show()


if __name__ == "__main__":
    print("=== planner unit tests ===")
    run_unit_tests(plot=True)
