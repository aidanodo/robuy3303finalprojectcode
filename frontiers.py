"""
ROB-UY 3303 - Final project: frontiers
Run the unit tests with:   python frontiers.py

A FRONTIER voxel is a free voxel with an unknown voxel next to it (6
neighbors): the border between what the robot has seen and what it has
not. Only voxels above the floor layer and below FRONTIER_MAX_Z_M count.
Frontier voxels that touch (26 neighbors) are grouped into CLUSTERS.

"Unknown" here means never hit and not cleared yet: a voxel hit once is
probably a surface, not a place worth exploring.
"""
import math

import numpy as np

import config
from voxel_map import VoxelMap, FREE


class Cluster:
    def __init__(self, voxels, vm):
        self.voxels = voxels                                # (N, 3) voxel indices
        self.size = len(voxels)
        self.centroid = vm.center_of(voxels).mean(axis=0)   # [x, y, z] (m)


def frontier_top_layer(vm):
    """Index of the first voxel layer above FRONTIER_MAX_Z_M."""
    return min(vm.shape[2], int(math.ceil(round((config.FRONTIER_MAX_Z_M - vm.lo[2]) / vm.voxel, 6))))


def frontier_layers(vm):
    """(k_lo, k_hi): the voxel layers k_lo <= k < k_hi where frontiers and
    unexplored voxels count. With the servo: above the floor layer and
    below FRONTIER_MAX_Z_M. Without: only the layer of the lidar plane, the
    only one a level scan can ever fill."""
    if not config.USE_SERVO:
        k = int(math.floor((config.LIDAR_HEIGHT_M - vm.lo[2]) / vm.voxel))
        return k, k + 1
    return 1, frontier_top_layer(vm)


def _keep_layers(mask, vm):
    k_lo, k_hi = frontier_layers(vm)
    mask[:, :, :k_lo] = False
    mask[:, :, k_hi:] = False
    return mask


def unexplored_mask(vm):
    """True for the voxels worth exploring: never hit, not free yet, in
    the layers of frontier_layers."""
    return _keep_layers((vm.hits == 0) & (vm.passes < config.FREE_PASSES), vm)


def frontier_mask(vm):
    """True for the frontier voxels."""
    unknown = unexplored_mask(vm)
    near = np.zeros(vm.shape, dtype=bool)                   # has an unexplored neighbor
    near[1:, :, :] |= unknown[:-1, :, :]
    near[:-1, :, :] |= unknown[1:, :, :]
    near[:, 1:, :] |= unknown[:, :-1, :]
    near[:, :-1, :] |= unknown[:, 1:, :]
    near[:, :, 1:] |= unknown[:, :, :-1]
    near[:, :, :-1] |= unknown[:, :, 1:]
    return _keep_layers((vm.states() == FREE) & near, vm)


def find_frontiers(vm, min_size=config.MIN_CLUSTER_VOXELS):
    """The frontier clusters of the voxel map, biggest first."""
    todo = set(map(tuple, np.argwhere(frontier_mask(vm)).tolist()))
    offsets = [(a, b, c) for a in (-1, 0, 1) for b in (-1, 0, 1) for c in (-1, 0, 1) if (a, b, c) != (0, 0, 0)]
    clusters = []
    while todo:
        seed = todo.pop()
        group, stack = [seed], [seed]
        while stack:
            i, j, k = stack.pop()
            for a, b, c in offsets:
                n = (i + a, j + b, k + c)
                if n in todo:
                    todo.remove(n)
                    group.append(n)
                    stack.append(n)
        if len(group) >= min_size:
            clusters.append(Cluster(np.array(group), vm))
    clusters.sort(key=lambda c: -c.size)
    return clusters


# =====================================================================
# UNIT TESTS
# =====================================================================
def _half_known_map():
    """A 3 x 3 x 1 m map: free for x < 1.5 m, unknown beyond."""
    vm = VoxelMap(lo=(0.0, 0.0, -0.05), hi=(3.0, 3.0, 0.95), voxel=0.10)
    vm.passes[:15, :, :] = config.FREE_PASSES
    return vm


def unit_test_1():
    """Half of the map is free: the frontier is the last free slice, one cluster."""
    vm = _half_known_map()
    mask = frontier_mask(vm)
    ok = np.all(mask[14, :, 1:]) and not np.any(mask[:14]) and not np.any(mask[15:]) and not np.any(mask[:, :, 0])
    clusters = find_frontiers(vm)
    ok &= len(clusters) == 1 and clusters[0].size == 30 * 9
    ok &= np.allclose(clusters[0].centroid, [1.45, 1.5, 0.5])
    return bool(ok)


def unit_test_2():
    """A wall (occupied) between free and unknown: no frontier. A fully known map: none."""
    vm = _half_known_map()
    vm.hits[15, :, :] = config.OCC_HITS
    ok = len(find_frontiers(vm)) == 0
    vm = _half_known_map()
    vm.passes[:] = config.FREE_PASSES
    ok &= len(find_frontiers(vm)) == 0
    return ok


def unit_test_3():
    """A wall with two holes: two clusters, biggest first; a hole of one
    voxel is too small to be a cluster."""
    vm = _half_known_map()
    vm.hits[15, :, :] = config.OCC_HITS
    vm.hits[15, 2:6, 1:6] = 0           # hole of 4 x 5 voxels
    vm.hits[15, 20:23, 1:5] = 0         # hole of 3 x 4 voxels
    vm.hits[15, 12, 5] = 0              # hole of 1 voxel
    clusters = find_frontiers(vm)
    return [c.size for c in clusters] == [20, 12]


def unit_test_4():
    """Frontiers above FRONTIER_MAX_Z_M are ignored."""
    vm = VoxelMap(lo=(0.0, 0.0, -0.05), hi=(3.0, 3.0, 1.95), voxel=0.10)
    vm.passes[:15, :, :] = config.FREE_PASSES
    mask = frontier_mask(vm)
    top = frontier_top_layer(vm)
    return bool(np.all(mask[14, :, 1:top]) and not np.any(mask[:, :, top:]))


def unit_test_5():
    """Without the servo: only the layer of the lidar plane has frontiers."""
    config.USE_SERVO = False
    vm = _half_known_map()
    mask = frontier_mask(vm)
    k = int(vm.voxel_of([0.5, 0.5, config.LIDAR_HEIGHT_M])[2])
    clusters = find_frontiers(vm)
    return bool(np.all(mask[14, :, k]) and mask.sum() == 30 and len(clusters) == 1 and clusters[0].size == 30)


def run_unit_tests():
    tests = [unit_test_1, unit_test_2, unit_test_3, unit_test_4, unit_test_5]
    n_passed = 0
    saved = config.USE_SERVO
    for test in tests:
        config.USE_SERVO = True             # tests 1 to 4 are about the 3D map; test 5 turns it off
        passed = test()
        config.USE_SERVO = saved
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    return n_passed == len(tests)


if __name__ == "__main__":
    print("=== frontiers unit tests ===")
    run_unit_tests()
