"""
ROB-UY 3303 - Final project: the 2D planning grid
Run the unit tests with:   python grid2d.py

The voxels between the floor and the robot height are collapsed into a 2D
grid with the same cells (x, y) as the voxel map:
    - a column with a hit in it is an OBSTACLE
    - obstacles are grown ("inflated") by the robot radius + a margin
      (configuration space, as in Labs 4 and 5), so we plan for a point
    - a column with no hit and no free voxel is UNKNOWN, and unknown = blocked

Two more layers are kept apart from the voxel map:
    extra_obstacle  - cells hit by the 2D scans while driving (safety
                      layer). Temporary: see clear_extra_obstacles
    forced_free     - cells the robot body has covered (it is standing
                      there, so they are free even if the lidar cannot see
                      the floor that close)

blocked[i, j] is the array the planner uses.
Units: meters. A cell is [i, j]; cell [0, 0] touches the corner lo.
"""
import math

import numpy as np

import config
from voxel_map import VoxelMap, FREE


def disk_offsets(radius_m, res):
    """Cell offsets (di, dj) inside a disk of radius_m. Half a cell is added
    to the radius: an obstacle can be anywhere inside its cell."""
    n = int(math.ceil(radius_m / res)) + 1
    return [(di, dj) for di in range(-n, n + 1) for dj in range(-n, n + 1)
            if math.hypot(di, dj) * res <= radius_m + res / 2.0]


def inflate(mask, radius_m, res):
    """Grows the True cells of a 2D boolean array by radius_m."""
    out = np.zeros_like(mask)
    ni, nj = mask.shape
    for di, dj in disk_offsets(radius_m, res):
        out[max(0, di):ni + min(0, di), max(0, dj):nj + min(0, dj)] |= \
            mask[max(0, -di):ni + min(0, -di), max(0, -dj):nj + min(0, -dj)]
    return out


class Grid2D:
    def __init__(self, lo, shape, res, inflate_m=config.INFLATE_M):
        """lo = corner [x, y] (m), shape = (n_i, n_j) cells, res = cell size (m)."""
        self.lo = np.array(lo[:2], dtype=float)
        self.shape = tuple(shape[:2])
        self.res = float(res)
        self.inflate_m = inflate_m
        self.obstacle = np.zeros(self.shape, dtype=bool)        # from the voxel map
        self.known_free = np.zeros(self.shape, dtype=bool)      # from the voxel map
        self.extra_obstacle = np.zeros(self.shape, dtype=bool)  # from the 2D scans (safety)
        self.forced_free = np.zeros(self.shape, dtype=bool)     # under the robot
        self.blocked = np.ones(self.shape, dtype=bool)          # all unknown at the start

    @classmethod
    def from_voxel_map(cls, vm, **kwargs):
        grid = cls(vm.lo, vm.shape, vm.voxel)
        grid.update_from_voxels(vm, **kwargs)
        return grid

    # ----------------------------------------------------------------
    # Coordinates
    # ----------------------------------------------------------------
    def cell_of(self, x, y):
        """Cell [i, j] that contains the position (x, y). May be out of the grid."""
        return [int(math.floor((x - self.lo[0]) / self.res)),
                int(math.floor((y - self.lo[1]) / self.res))]

    def center_of(self, i, j):
        """Center [x, y] (m) of the cell [i, j]."""
        return [self.lo[0] + (i + 0.5) * self.res, self.lo[1] + (j + 0.5) * self.res]

    def in_bounds(self, i, j):
        return 0 <= i < self.shape[0] and 0 <= j < self.shape[1]

    def is_blocked(self, x, y):
        """True if the robot center cannot be at (x, y) (outside = blocked)."""
        i, j = self.cell_of(x, y)
        return not self.in_bounds(i, j) or bool(self.blocked[i, j])

    # ----------------------------------------------------------------
    # Updates
    # ----------------------------------------------------------------
    def update_from_voxels(self, vm, z_lo=config.GRID_Z_LO_M, z_hi=config.ROBOT_HEIGHT_M,
                           min_hits=config.GRID_MIN_HITS):
        """Collapses the voxel layers between the heights z_lo and z_hi (m)."""
        k_lo = max(0, int(math.floor(round((z_lo - vm.lo[2]) / vm.voxel, 6))))
        k_hi = min(vm.shape[2], int(math.ceil(round((z_hi - vm.lo[2]) / vm.voxel, 6))))
        self.obstacle = np.any(vm.hits[:, :, k_lo:k_hi] >= min_hits, axis=2)
        self.known_free = np.any(vm.states()[:, :, k_lo:k_hi] == FREE, axis=2)
        self.rebuild()

    def add_obstacle_points(self, points_xy):
        """Safety layer: marks the cells of the 2D scan hits [[x, y], ...]
        as obstacles. Returns True if a cell that was not blocked is now blocked."""
        P = np.asarray(points_xy, dtype=float).reshape(-1, 2)
        idx = np.floor((P - self.lo) / self.res).astype(np.int64)
        idx = idx[np.all((idx >= 0) & (idx < np.array(self.shape)), axis=1)]
        if not len(idx) or np.all(self.extra_obstacle[idx[:, 0], idx[:, 1]]):
            return False                                    # nothing new
        before = self.blocked.copy()
        self.extra_obstacle[idx[:, 0], idx[:, 1]] = True
        self.rebuild()
        return bool(np.any(self.blocked & ~before))

    def clear_extra_obstacles(self):
        """Forgets the cells added by the 2D scans. Called at each new
        target and each new sweep: with the odometry drift, old 2D hits end
        up in the wrong cells and would slowly close the free space. The
        scans of the next drive put back what is really there."""
        if self.extra_obstacle.any():
            self.extra_obstacle[:] = False
            self.rebuild()

    def mark_free_disk(self, x, y, radius_m=config.ROBOT_RADIUS_M, rebuild=True):
        """The robot is at (x, y): the cells under its body are free.
        rebuild=False: blocked is not recomputed (call rebuild() later)."""
        i0, j0 = self.cell_of(x, y)
        n = int(math.ceil(radius_m / self.res))
        for i in range(i0 - n, i0 + n + 1):
            for j in range(j0 - n, j0 + n + 1):
                cx, cy = self.center_of(i, j)
                if self.in_bounds(i, j) and math.hypot(cx - x, cy - y) <= radius_m + self.res / 2.0:
                    self.forced_free[i, j] = True
        if rebuild:
            self.rebuild()

    def rebuild(self):
        """Computes blocked from the four layers."""
        obstacle = self.obstacle | self.extra_obstacle
        unknown = ~(self.known_free | self.forced_free)
        self.blocked = unknown | inflate(obstacle, self.inflate_m, self.res)


# =====================================================================
# UNIT TESTS
# =====================================================================
def _free_room():
    """A 3 m x 3 m x 1 m voxel map, voxels of 0.10 m, floor in the middle of
    layer 0, with every voxel of the layers 1 to 3 (0.05 to 0.35 m) free."""
    vm = VoxelMap(lo=(0.0, 0.0, -0.05), hi=(3.0, 3.0, 0.95), voxel=0.10)
    vm.passes[:, :, 1:4] = config.FREE_PASSES
    return vm


def unit_test_1():
    """Unknown = blocked: an empty voxel map gives a fully blocked grid, a
    free room gives a fully free grid."""
    empty = VoxelMap(lo=(0.0, 0.0, -0.05), hi=(3.0, 3.0, 0.95), voxel=0.10)
    ok = np.all(Grid2D.from_voxel_map(empty).blocked)
    ok &= not np.any(Grid2D.from_voxel_map(_free_room()).blocked)
    return bool(ok)


def unit_test_2():
    """One hit at robot height: blocked up to INFLATE_M = 0.15 m around it
    (+ half a cell), free beyond."""
    vm = _free_room()
    vm.hits[15, 15, 2] = 1                                  # a single hit is enough
    grid = Grid2D.from_voxel_map(vm)
    ok = True
    for i in range(30):
        for j in range(30):
            d = math.hypot(i - 15, j - 15) * 0.10
            ok &= bool(grid.blocked[i, j]) == (d <= 0.15 + 0.05)
    ok &= grid.is_blocked(1.55, 1.55) and grid.is_blocked(1.75, 1.55) and not grid.is_blocked(1.85, 1.55)
    ok &= grid.is_blocked(-0.5, 1.0)                        # outside the grid
    return bool(ok)


def unit_test_3():
    """Hits on the floor layer or above the robot height do not block."""
    vm = _free_room()
    vm.hits[:, :, 0] = 5                                    # the floor
    vm.hits[10, 10, 4:] = 5                                 # an overhang above 0.35 m
    return not np.any(Grid2D.from_voxel_map(vm).blocked)


def unit_test_4():
    """The safety layer: a 2D scan hit blocks its cell (inflated), and stays
    blocked when the grid is rebuilt from the voxel map."""
    vm = _free_room()
    grid = Grid2D.from_voxel_map(vm)
    ok = grid.add_obstacle_points([[2.05, 1.05]]) and grid.is_blocked(2.05, 1.05) and grid.is_blocked(2.15, 1.15)
    ok &= not grid.add_obstacle_points([[2.05, 1.05]])      # nothing new the second time
    grid.update_from_voxels(vm)
    ok &= grid.is_blocked(2.05, 1.05) and not grid.is_blocked(1.05, 2.05)
    return bool(ok)


def unit_test_5():
    """The cells under the robot are free even if unknown, but not if an
    obstacle is next to them."""
    vm = VoxelMap(lo=(0.0, 0.0, -0.05), hi=(3.0, 3.0, 0.95), voxel=0.10)
    grid = Grid2D.from_voxel_map(vm)
    grid.mark_free_disk(1.50, 1.50)
    ok = not grid.is_blocked(1.45, 1.45) and not grid.is_blocked(1.55, 1.55) and grid.is_blocked(1.85, 1.50)
    grid.add_obstacle_points([[1.65, 1.55]])
    ok &= grid.is_blocked(1.55, 1.55)
    return bool(ok)


def run_unit_tests():
    tests = [unit_test_1, unit_test_2, unit_test_3, unit_test_4, unit_test_5]
    n_passed = 0
    for test in tests:
        passed = test()
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    return n_passed == len(tests)


if __name__ == "__main__":
    print("=== grid2d unit tests ===")
    run_unit_tests()
