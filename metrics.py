"""
ROB-UY 3303 - Final project: metrics
Run the unit tests with:   python metrics.py

  - obstacle position error: distance from each occupied voxel to the
    closest ground truth surface (the walls and boxes of map_final.py)
  - percent volume explored: known voxels / voxels the robot could know
  - time to goal, path length, collision count: counted by the explorer
"""
import csv
import os
import time

import numpy as np

import config
import map_final
from sim import World
from voxel_map import VoxelMap, UNKNOWN


def obstacle_position_error(vm, world):
    """(mean, 95th percentile, max) distance (m) from the centers of the
    occupied voxels to the closest true surface. None if nothing is occupied.
    A perfect map still has up to half a voxel of error."""
    centers = vm.occupied_centers()
    if not len(centers):
        return None
    d = world.surface_distance(centers)
    return float(d.mean()), float(np.percentile(d, 95)), float(d.max())


def observable_mask(vm, world):
    """True for the voxels the robot could see: inside the room and not
    deep inside a box."""
    i, j, k = np.indices(vm.shape)
    C = vm.center_of(np.stack([i, j, k], axis=-1).reshape(-1, 3))
    x0, y0, x1, y1 = world.room
    half = vm.voxel / 2.0
    ok = (C[:, 0] > x0 - half) & (C[:, 0] < x1 + half) & (C[:, 1] > y0 - half) & (C[:, 1] < y1 + half)
    for box in world.boxes:
        lo, hi = np.array(box[:3]) + half, np.array(box[3:]) - half
        ok &= ~np.all((C > lo) & (C < hi), axis=1)
    return ok.reshape(vm.shape)


def percent_explored(vm, world):
    """Percentage of the observable voxels that are free or occupied."""
    mask = observable_mask(vm, world)
    return 100.0 * np.count_nonzero((vm.states() != UNKNOWN) & mask) / max(1, np.count_nonzero(mask))


def summary(explorer):
    """All the metrics of a run, as a dictionary."""
    world = World(explorer.map_name)
    err = obstacle_position_error(explorer.vm, world)
    return {
        "map": explorer.map_name,
        "state": explorer.state,
        "time_s": round(explorer.t, 1),
        "explored_pct": round(percent_explored(explorer.vm, world), 1),
        "occupied_voxels": int(np.count_nonzero(explorer.vm.hits >= config.OCC_HITS)),
        "obstacle_err_mean_m": None if err is None else round(err[0], 3),
        "obstacle_err_p95_m": None if err is None else round(err[1], 3),
        "obstacle_err_max_m": None if err is None else round(err[2], 3),
        "path_length_m": round(explorer.odom.path_length, 2),
        "scans": explorer.n_scans,
        "halts": explorer.n_halts,
        "replans": explorer.n_replans,
        "collisions": explorer.collisions,
        "time_to_goal_s": None if explorer.time_to_goal is None else round(explorer.time_to_goal, 1),
        "goal_path_length_m": None if explorer.goal_path_length is None else round(explorer.goal_path_length, 2),
        "odometry_error_m": None if explorer.odometry_error() is None else round(explorer.odometry_error(), 3),
    }


def save_csv(row, folder=None):
    """Appends one summary to metrics_log.csv in this folder. Returns the file name."""
    folder = folder or os.path.dirname(os.path.abspath(__file__))
    path = os.path.join(folder, "metrics_log.csv")
    new = not os.path.exists(path)
    with open(path, "a", newline="") as f:
        w = csv.writer(f)
        if new:
            w.writerow(["date"] + list(row.keys()))
        w.writerow([time.strftime("%Y-%m-%d %H:%M:%S")] + list(row.values()))
    return os.path.basename(path)


# =====================================================================
# UNIT TESTS
# =====================================================================
def unit_test_1():
    """Position error: voxels on a wall have 0 error, a voxel 0.3 m inside the room has 0.3 m."""
    world = World("empty_room")
    vm = VoxelMap(*map_final.arena("empty_room"))
    i, j, k = vm.voxel_of([4.0, 1.0, 0.5])
    vm.hits[i, j, k] = vm.hits[i, j + 1, k] = vm.hits[i, j + 2, k] = config.OCC_HITS
    e0 = obstacle_position_error(vm, world)
    vm.hits[i - 3, j, k] = config.OCC_HITS
    e1 = obstacle_position_error(vm, world)
    return max(e0) < 1e-9 and abs(e1[2] - 0.3) < 1e-9 and abs(e1[0] - 0.075) < 1e-9


def unit_test_2():
    """Percent explored: 0 for a new map, 100 when every voxel in the room
    is known, even if the margin outside the walls is not."""
    world = World("test_room")
    vm = VoxelMap(*map_final.arena("test_room"))
    ok = percent_explored(vm, world) == 0.0
    vm.passes[observable_mask(vm, world)] = config.FREE_PASSES
    ok &= percent_explored(vm, world) == 100.0 and vm.percent_explored() < 100.0
    return bool(ok)


def run_unit_tests():
    tests = [unit_test_1, unit_test_2]
    n_passed = 0
    for test in tests:
        passed = test()
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    return n_passed == len(tests)


if __name__ == "__main__":
    print("=== metrics unit tests ===")
    run_unit_tests()
