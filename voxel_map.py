"""
ROB-UY 3303 - Final project: the 3D voxel map
Run the unit tests with:   python voxel_map.py

A dense 3D array of voxels. Each voxel has two counters:
    hits    - number of lidar returns that ended inside it
    passes  - number of lidar rays that went through it
and one of three states:
    OCCUPIED  if hits >= OCC_HITS
    FREE      if passes >= FREE_PASSES and hits == 0
    UNKNOWN   otherwise

A SWEEP (all the points of one stationary 3D scan) is inserted in one call:
  1. the endpoints first: every return adds a hit to its voxel
  2. then the rays: each ray adds a pass to the voxels between the sensor
     and its endpoint (3D DDA, Amanatides and Woo). The ray stops one voxel
     before the endpoint voxel, and a voxel hit in the same sweep is never
     given a pass, so a grazing ray cannot erase a wall seen by another ray.

Units: meters. Points are numpy arrays [x, y, z] in the world frame.
"""
import math

import numpy as np

import config

UNKNOWN, FREE, OCCUPIED = 0, 1, 2


class VoxelMap:
    def __init__(self, lo, hi, voxel=config.VOXEL_M):
        """lo, hi = opposite corners [x, y, z] of the box (m), e.g. from
        map_final.arena(name)."""
        self.lo = np.array(lo, dtype=float)
        self.voxel = float(voxel)
        self.shape = tuple(int(math.ceil(round((h - l) / self.voxel, 6))) for l, h in zip(lo, hi))
        self.hi = self.lo + np.array(self.shape) * self.voxel
        self.hits = np.zeros(self.shape, dtype=np.uint32)
        self.passes = np.zeros(self.shape, dtype=np.uint32)

    # ----------------------------------------------------------------
    # Coordinates
    # ----------------------------------------------------------------
    def voxel_of(self, P):
        """Index [i, j, k] of the voxel that contains the point(s) P.
        P = [x, y, z] or an (N, 3) array. The index may be out of the map."""
        return np.floor((np.asarray(P, dtype=float) - self.lo) / self.voxel).astype(np.int64)

    def center_of(self, idx):
        """Center [x, y, z] (m) of the voxel(s) of index idx."""
        return self.lo + (np.asarray(idx) + 0.5) * self.voxel

    def in_bounds(self, idx):
        """True where the index [i, j, k] (or each row of an (N, 3) array) is in the map."""
        idx = np.asarray(idx)
        return np.all((idx >= 0) & (idx < np.array(self.shape)), axis=-1)

    # ----------------------------------------------------------------
    # Insertion
    # ----------------------------------------------------------------
    def insert_sweep(self, origin, points):
        """Inserts one sweep. points = (N, 3) array of returns. origin =
        sensor position [x, y, z] (inside the map), or an (N, 3) array with
        the sensor position of each return (it moves a little when the
        lidar tilts). A return outside the map adds no hit, but its ray
        still clears the voxels up to the border of the map."""
        P = np.asarray(points, dtype=float).reshape(-1, 3)
        if len(P) == 0:
            return
        origin = np.broadcast_to(np.asarray(origin, dtype=float), P.shape)
        if not np.all(self.in_bounds(self.voxel_of(origin))):
            raise ValueError("a sensor origin is outside the voxel map")
        n_voxels = self.hits.size

        # 1. endpoints first
        end = self.voxel_of(P)
        ok = self.in_bounds(end)
        hit_counts = np.bincount(np.ravel_multi_index(end[ok].T, self.shape), minlength=n_voxels)

        # 2. rays, never through a voxel hit in this sweep
        pass_counts = np.bincount(self._traverse(origin, P, end), minlength=n_voxels)
        pass_counts[hit_counts > 0] = 0

        self.hits += hit_counts.reshape(self.shape).astype(np.uint32)
        self.passes += pass_counts.reshape(self.shape).astype(np.uint32)

    def _traverse(self, origin, P, end):
        """3D DDA for all the rays origin -> P[n] at once. Returns the flat
        indices of the voxels crossed (one entry per ray and voxel), from
        the voxel of the origin up to one voxel before the endpoint voxel
        end[n], or up to the border of the map."""
        n = len(P)
        shape = np.array(self.shape)
        d = P - origin                              # the ray is origin + t * d, t in [0, 1]
        origin = np.broadcast_to(np.asarray(origin, dtype=float), P.shape)
        cur = self.voxel_of(origin).copy()
        step = np.sign(d).astype(np.int64)
        with np.errstate(divide="ignore", invalid="ignore"):
            # t needed to cross one voxel along each axis, and t of the next border
            t_delta = np.where(d != 0, self.voxel / np.abs(d), np.inf)
            border = self.lo + (cur + (step > 0)) * self.voxel
            t_max = np.where(d != 0, (border - origin) / d, np.inf)

        crossed = []
        active = np.arange(n)                       # rays still moving
        while active.size:
            active = active[np.any(cur[active] != end[active], axis=1)]
            if not active.size:
                break
            crossed.append(np.ravel_multi_index(cur[active].T, self.shape))
            # move each ray into the next voxel: across the closest border
            axis = np.argmin(t_max[active], axis=1)
            keep = t_max[active, axis] <= 1.0       # False: the ray is over (rounding)
            cur[active, axis] += step[active, axis]
            t_max[active, axis] += t_delta[active, axis]
            new = cur[active, axis]
            keep &= (new >= 0) & (new < shape[axis])    # False: the ray left the map
            active = active[keep]
        if not crossed:
            return np.zeros(0, dtype=np.int64)
        return np.concatenate(crossed)

    # ----------------------------------------------------------------
    # States
    # ----------------------------------------------------------------
    def states(self):
        """Array (same shape as the map) of UNKNOWN / FREE / OCCUPIED."""
        s = np.full(self.shape, UNKNOWN, dtype=np.uint8)
        s[(self.passes >= config.FREE_PASSES) & (self.hits == 0)] = FREE
        s[self.hits >= config.OCC_HITS] = OCCUPIED
        return s

    def occupied_centers(self):
        """(N, 3) array: centers (m) of the occupied voxels."""
        return self.center_of(np.argwhere(self.hits >= config.OCC_HITS))

    def percent_explored(self):
        """Percentage of the voxels of the map that are free or occupied."""
        return 100.0 * np.count_nonzero(self.states() != UNKNOWN) / self.hits.size


# =====================================================================
# UNIT TESTS
# =====================================================================
def _test_map():
    return VoxelMap(lo=(0.0, 0.0, 0.0), hi=(4.0, 4.0, 2.0), voxel=0.10)


def unit_test_1():
    """Coordinates: point -> voxel -> center, and the bounds."""
    vm = _test_map()
    ok = vm.shape == (40, 40, 20)
    ok &= vm.voxel_of([0.25, 1.01, 1.99]).tolist() == [2, 10, 19]
    ok &= np.allclose(vm.center_of([2, 10, 19]), [0.25, 1.05, 1.95])
    ok &= bool(vm.in_bounds([39, 39, 19])) and not vm.in_bounds([40, 0, 0]) and not vm.in_bounds([0, -1, 0])
    return ok


def unit_test_2():
    """One ray along +x: a pass in each voxel before the endpoint voxel,
    a hit in the endpoint voxel, nothing behind it."""
    vm = _test_map()
    vm.insert_sweep([0.55, 2.05, 1.05], [[2.55, 2.05, 1.05]])
    row = vm.passes[:, 20, 10]
    ok = row[5:25].tolist() == [1] * 20 and row.sum() == 20 and vm.passes.sum() == 20
    ok &= vm.hits[25, 20, 10] == 1 and vm.hits.sum() == 1
    return bool(ok)


def unit_test_3():
    """The DDA against brute force: 300 random rays, each compared with the
    voxels found by sampling the ray every 0.5 mm."""
    rng = np.random.default_rng(0)
    vm = _test_map()
    for _ in range(300):
        o = rng.uniform([0.1, 0.1, 0.1], [3.9, 3.9, 1.9])
        p = rng.uniform([0.1, 0.1, 0.1], [3.9, 3.9, 1.9])
        end = vm.voxel_of(p)
        dda = set(vm._traverse(o, p[None, :], end[None, :]).tolist())
        if len(dda) != len(vm._traverse(o, p[None, :], end[None, :])):
            return False                                    # a voxel crossed twice
        t = np.linspace(0.0, 1.0, int(np.linalg.norm(p - o) / 0.0005) + 2)[:, None]
        idx = vm.voxel_of(o + t * (p - o))
        idx = idx[np.any(idx != end, axis=1)]
        brute = set(np.ravel_multi_index(idx.T, vm.shape).tolist())
        # the DDA may also find a voxel whose corner the samples jumped over
        if not brute <= dda or len(dda) - len(brute) > 2:
            return False
    return True


def unit_test_4():
    """A flat wall at x = 3.03 m seen from one point, 3 sweeps: the wall
    voxels are occupied, the space in front is free, behind it is unknown."""
    vm = _test_map()
    y, z = np.meshgrid(np.arange(1.0, 3.0, 0.02), np.arange(0.2, 1.5, 0.02))
    wall = np.column_stack([np.full(y.size, 3.03), y.ravel(), z.ravel()])
    origin = [0.55, 2.05, 0.55]
    for _ in range(3):
        vm.insert_sweep(origin, wall)
    s = vm.states()
    ok = np.all(s[30, 10:30, 2:15] == OCCUPIED)             # the wall
    ok &= not np.any(s[:30] == OCCUPIED)                    # nothing in front of it
    ok &= np.all(s[31:] == UNKNOWN)                         # nothing known behind it
    ok &= np.all(s[5:30, 20, 5] == FREE)                    # the ray straight ahead
    ok &= not np.any(vm.passes[30] > 0)                     # the wall was never cleared
    ok &= 0.0 < vm.percent_explored() < 100.0
    return bool(ok)


def unit_test_5():
    """A voxel hit in a sweep is not cleared by another ray of the same
    sweep that goes through it."""
    vm = _test_map()
    sweep = [[2.05, 2.05, 1.05],        # ends in voxel (20, 20, 10)
             [3.05, 2.05, 1.05]]        # goes through that voxel
    for _ in range(3):
        vm.insert_sweep([0.55, 2.05, 1.05], sweep)
    ok = vm.passes[20, 20, 10] == 0 and vm.hits[20, 20, 10] == 3
    ok &= vm.passes[21, 20, 10] == 3 and vm.states()[20, 20, 10] == OCCUPIED
    return bool(ok)


def unit_test_6():
    """A return outside the map: no hit, the ray clears up to the border."""
    vm = _test_map()
    vm.insert_sweep([0.55, 2.05, 1.05], [[9.0, 2.05, 1.05], [0.55, 2.05, -3.0]])
    ok = vm.hits.sum() == 0
    ok &= vm.passes[5:, 20, 10].tolist() == [2] + [1] * 34 # +x, to the border (both rays start in voxel 5)
    ok &= vm.passes[5, 20, :10].tolist() == [1] * 10       # -z, to the border
    try:
        vm.insert_sweep([-1.0, 0.0, 0.0], [[1.0, 1.0, 1.0]])
        ok = False                                          # origin outside: must raise
    except ValueError:
        pass
    return bool(ok)


def unit_test_7():
    """The thresholds of the three states."""
    vm = _test_map()
    vm.hits[0, 0, 0] = config.OCC_HITS - 1                  # not enough hits
    vm.hits[1, 0, 0] = config.OCC_HITS
    vm.passes[2, 0, 0] = config.FREE_PASSES - 1             # not enough passes
    vm.passes[3, 0, 0] = config.FREE_PASSES
    vm.passes[4, 0, 0] = 50                                 # many passes but one hit
    vm.hits[4, 0, 0] = 1
    return vm.states()[:5, 0, 0].tolist() == [UNKNOWN, OCCUPIED, UNKNOWN, FREE, UNKNOWN]


def run_unit_tests():
    tests = [unit_test_1, unit_test_2, unit_test_3, unit_test_4, unit_test_5, unit_test_6, unit_test_7]
    n_passed = 0
    for test in tests:
        passed = test()
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    return n_passed == len(tests)


if __name__ == "__main__":
    print("=== voxel_map unit tests ===")
    run_unit_tests()
