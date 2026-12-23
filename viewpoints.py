"""
ROB-UY 3303 - Final project: viewpoints (where to scan next)
Run the unit tests with:   python viewpoints.py

For each frontier cluster we sample free, reachable robot positions near
it. For each candidate we PREDICT what a sweep from there would show: rays
are cast through the voxel map, in the directions the tilted lidar can
look, and the unexplored voxels they cross before a surface are counted
(the GAIN). The best candidate has the highest
        score = gain * exp(-GAIN_LAMBDA * path length)
Clusters that show too little, or that are still there after several
visits, are blacklisted.
"""
import heapq
import math

import numpy as np

import config
import frontiers
from grid2d import Grid2D
from planner import NEIGHBORS
from sweep import sweep_headings
from voxel_map import VoxelMap


class Viewpoint:
    def __init__(self, x, y, theta, gain, path_length, cluster):
        self.x, self.y, self.theta = x, y, theta
        self.gain = gain                    # unexplored voxels a sweep should show
        self.path_length = path_length      # m, along the grid
        self.score = gain * math.exp(-config.GAIN_LAMBDA * path_length)
        self.cluster = cluster


class Blacklist:
    def __init__(self):
        self.viewpoints = []                # [x, y] of poses that could not be reached
        self.clusters = []                  # [x, y, z] of cluster centers not worth a visit
        self.visits = {}                    # cluster center (rounded) -> number of visits

    def add_viewpoint(self, x, y):
        self.viewpoints.append([x, y])

    def viewpoint_ok(self, x, y):
        return all(math.hypot(x - p[0], y - p[1]) > config.BLACKLIST_RADIUS_M for p in self.viewpoints)

    def add_cluster(self, centroid):
        self.clusters.append(list(centroid))

    def cluster_ok(self, centroid):
        return all(np.linalg.norm(np.asarray(centroid) - p) > config.BLACKLIST_RADIUS_M for p in self.clusters)

    def count_visit(self, centroid):
        """The robot goes to see this cluster. Returns the number of visits so far."""
        key = tuple(int(round(v / 0.5)) for v in centroid)
        self.visits[key] = self.visits.get(key, 0) + 1
        return self.visits[key]

    def visits_of(self, centroid):
        return self.visits.get(tuple(int(round(v / 0.5)) for v in centroid), 0)


# =====================================================================
# REACHABLE CELLS AND PATH LENGTHS
# =====================================================================
def distance_map(grid, P_start):
    """Dijkstra from the robot position over the whole grid (same moves as
    the A* planner). Returns an array: path length (m) from P_start to each
    cell, inf if it cannot be reached."""
    ni, nj = grid.shape
    blocked = grid.blocked.tolist()
    dist = np.full(grid.shape, np.inf)
    start = tuple(grid.cell_of(P_start[0], P_start[1]))
    if not grid.in_bounds(*start):
        return dist
    dist[start] = 0.0
    heap = [(0.0, start)]
    while heap:
        d, (i, j) = heapq.heappop(heap)
        if d > dist[i, j]:
            continue
        for di, dj, cost in NEIGHBORS:
            a, b = i + di, j + dj
            if not (0 <= a < ni and 0 <= b < nj) or blocked[a][b]:
                continue
            if di and dj and (blocked[a][j] or blocked[i][b]):
                continue
            nd = d + cost * grid.res
            if nd < dist[a, b]:
                dist[a, b] = nd
                heapq.heappush(heap, (nd, (a, b)))
    return dist


# =====================================================================
# INFORMATION GAIN
# =====================================================================
_DIRS = {}                      # USE_SERVO -> directions


def min_gain():
    """Smallest gain worth a visit (fewer voxels can be seen without the servo)."""
    return config.MIN_GAIN_VOXELS if config.USE_SERVO else config.MIN_GAIN_VOXELS_2D


def gain_directions():
    """Unit vectors (N, 3), robot frame: where the lidar looks during the
    sweeps of one stop (coarser than the real sweep). Without the servo:
    a level fan of rays, finer in bearing."""
    if config.USE_SERVO not in _DIRS:
        if config.USE_SERVO:
            pitch = np.arange(config.PITCH_MIN_RAD, config.PITCH_MAX_RAD + 1e-9, config.GAIN_PITCH_STEP_RAD)
            bearing = np.arange(0.0, 2 * math.pi, config.GAIN_BEARING_STEP_RAD)
        else:
            pitch = np.array([0.0])
            bearing = np.arange(0.0, 2 * math.pi, config.GAIN_BEARING_STEP_RAD / 5.0)
        p, b = np.meshgrid(pitch, bearing)
        p, b = p.ravel(), b.ravel()
        d = np.column_stack([np.cos(b) * np.cos(p), np.sin(b), np.cos(b) * np.sin(p)])
        out = []
        n = sweep_headings()
        for h in range(n):
            a = h * math.pi / n
            c, s = math.cos(a), math.sin(a)
            out.append(np.column_stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]]))
        _DIRS[config.USE_SERVO] = np.vstack(out)
    return _DIRS[config.USE_SERVO]


def information_gain(vm, x, y, theta, unexplored=None, opaque=None):
    """Number of unexplored voxels that the sweeps of a stop at the pose
    (x, y, theta) should show. A ray stops at the first voxel with a hit."""
    if unexplored is None:
        unexplored = frontiers.unexplored_mask(vm)
    if opaque is None:
        opaque = vm.hits > 0
    d = gain_directions()
    c, s = math.cos(theta), math.sin(theta)
    D = np.column_stack([c * d[:, 0] - s * d[:, 1], s * d[:, 0] + c * d[:, 1], d[:, 2]])
    origin = np.array([x, y, config.LIDAR_HEIGHT_M])
    alive = np.arange(len(D))
    seen = []
    step = vm.voxel / 2.0
    for n in range(1, int(config.GAIN_RANGE_M / step) + 1):
        idx = vm.voxel_of(origin + D[alive] * (n * step))
        inside = vm.in_bounds(idx)
        alive, idx = alive[inside], idx[inside]
        if not alive.size:
            break
        i, j, k = idx[:, 0], idx[:, 1], idx[:, 2]
        stop = opaque[i, j, k]
        new = unexplored[i, j, k]
        seen.append(np.ravel_multi_index((i[new], j[new], k[new]), vm.shape))
        alive = alive[~stop]
    return len(np.unique(np.concatenate(seen))) if seen else 0


# =====================================================================
# SELECTION
# =====================================================================
def candidates_near(grid, dist, cluster, rng):
    """Up to VP_SAMPLES_PER_CLUSTER free reachable cells [i, j] between
    VP_MIN_DIST_M and VP_MAX_DIST_M (horizontal) from the cluster center."""
    ii, jj = np.nonzero(np.isfinite(dist) & ~grid.blocked)
    if not len(ii):
        return []
    cx = grid.lo[0] + (ii + 0.5) * grid.res
    cy = grid.lo[1] + (jj + 0.5) * grid.res
    d = np.hypot(cx - cluster.centroid[0], cy - cluster.centroid[1])
    ok = np.flatnonzero((d >= config.VP_MIN_DIST_M) & (d <= config.VP_MAX_DIST_M))
    if len(ok) > config.VP_SAMPLES_PER_CLUSTER:
        ok = rng.choice(ok, config.VP_SAMPLES_PER_CLUSTER, replace=False)
    return [[int(ii[n]), int(jj[n])] for n in ok]


def select_viewpoint(vm, grid, X, clusters, blacklist, rng=None):
    """The best viewpoint, or None if no cluster is worth a visit (the
    exploration is over). X = robot pose. Clusters whose best candidate
    shows less than MIN_GAIN_VOXELS are added to the blacklist.
    Also returns the list of all the candidates (for the GUI)."""
    rng = rng or np.random.default_rng(0)
    dist = distance_map(grid, X)
    unexplored = frontiers.unexplored_mask(vm)
    opaque = vm.hits > 0
    all_candidates = []
    todo = [c for c in clusters if blacklist.cluster_ok(c.centroid)][:config.VP_MAX_CLUSTERS]
    for cluster in todo:
        best_gain, n_candidates = 0, 0
        for i, j in candidates_near(grid, dist, cluster, rng):
            x, y = grid.center_of(i, j)
            if not blacklist.viewpoint_ok(x, y):
                continue
            n_candidates += 1
            theta = math.atan2(cluster.centroid[1] - y, cluster.centroid[0] - x)
            gain = information_gain(vm, x, y, theta, unexplored, opaque)
            best_gain = max(best_gain, gain)
            if gain >= min_gain():
                all_candidates.append(Viewpoint(x, y, theta, gain, float(dist[i, j]), cluster))
        if n_candidates and best_gain < min_gain():
            blacklist.add_cluster(cluster.centroid)         # nothing to see there
    if not all_candidates:
        return None, []
    best = max(all_candidates, key=lambda v: v.score)
    return best, all_candidates


# =====================================================================
# UNIT TESTS
# =====================================================================
def _two_rooms():
    """A 4 x 3 m map. Left part (x < 2) explored and free, with the wall
    x = 2 seen except a doorway (y from 1.0 to 2.0). Right part unknown."""
    vm = VoxelMap(lo=(0.0, 0.0, -0.05), hi=(4.0, 3.0, 1.45), voxel=0.10)
    vm.passes[:20, :, :] = config.FREE_PASSES
    vm.hits[:20, :, 0] = config.OCC_HITS                    # floor
    vm.passes[:20, :, 0] = 0
    vm.hits[20, :, :] = config.OCC_HITS                     # wall
    vm.hits[20, 10:20, :] = 0                               # doorway
    vm.hits[20, 10:20, 0] = config.OCC_HITS
    grid = Grid2D.from_voxel_map(vm)
    return vm, grid


def unit_test_1():
    """Distance map: straight line length on free cells, inf behind a wall
    and in the unknown."""
    vm, grid = _two_rooms()
    dist = distance_map(grid, [0.55, 0.55])
    i, j = grid.cell_of(1.55, 0.55)
    a, b = grid.cell_of(3.05, 0.55)
    return abs(dist[i, j] - 1.0) < 1e-9 and math.isinf(dist[a, b]) and dist[tuple(grid.cell_of(0.55, 0.55))] == 0.0


def unit_test_2():
    """Gain: in front of the doorway the robot sees much more unknown than
    behind the wall, and nothing counts once everything is known."""
    vm, _ = _two_rooms()
    g_door = information_gain(vm, 1.55, 1.55, 0.0)
    g_wall = information_gain(vm, 1.55, 0.35, 0.0)
    vm.passes[21:, :, 1:] = config.FREE_PASSES
    vm.passes[20, 10:20, 1:] = config.FREE_PASSES
    return g_door > 3 * max(g_wall, 1) and g_door > config.MIN_GAIN_VOXELS and information_gain(vm, 1.55, 1.55, 0.0) == 0


def unit_test_3():
    """Selection: the viewpoint is free, reachable, near the doorway, with
    score = gain * exp(-lambda * path length)."""
    vm, grid = _two_rooms()
    clusters = frontiers.find_frontiers(vm)
    best, cands = select_viewpoint(vm, grid, [0.55, 0.55, 0.0], clusters, Blacklist())
    if best is None:
        return False
    ok = not grid.is_blocked(best.x, best.y) and best in cands
    ok &= math.hypot(best.x - 2.0, best.y - 1.5) <= config.VP_MAX_DIST_M + 0.6
    ok &= abs(best.score - best.gain * math.exp(-config.GAIN_LAMBDA * best.path_length)) < 1e-9
    ok &= all(best.score >= c.score for c in cands)
    return bool(ok)


def unit_test_4():
    """Blacklist: a blacklisted cluster gives no viewpoint; with everything
    explored the selection returns None (exploration over)."""
    vm, grid = _two_rooms()
    clusters = frontiers.find_frontiers(vm)
    bl = Blacklist()
    for c in clusters:
        bl.add_cluster(c.centroid)
    ok = select_viewpoint(vm, grid, [0.55, 0.55, 0.0], clusters, bl)[0] is None
    ok &= bl.count_visit([1.0, 1.0, 0.5]) == 1 and bl.count_visit([1.1, 0.9, 0.5]) == 2
    bl.add_viewpoint(1.0, 1.0)
    ok &= not bl.viewpoint_ok(1.1, 1.1) and bl.viewpoint_ok(2.0, 2.0)
    return bool(ok)


def run_unit_tests():
    tests = [unit_test_1, unit_test_2, unit_test_3, unit_test_4]
    n_passed = 0
    saved = config.USE_SERVO
    for test in tests:
        config.USE_SERVO = True             # the tests are about the 3D map
        passed = test()
        config.USE_SERVO = saved
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    return n_passed == len(tests)


if __name__ == "__main__":
    print("=== viewpoints unit tests ===")
    run_unit_tests()
