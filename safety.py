"""
ROB-UY 3303 - Final project: the safety layer (2D scans while driving)
Run the unit tests with:   python safety.py

While the robot drives, the servo is level and the lidar is a 2D scanner.
Every scan:
  1. its close hits are added to the planning grid (grid.extra_obstacle)
  2. if a hit is inside the STOP ZONE (a rectangle in front of the robot),
     the robot halts
  3. if the rest of the path now crosses a blocked cell, the robot replans
"""
import math

import numpy as np

import config
import sensors


def level_scan_points(tel, X):
    """(robot_xy, world_xy): the hits of a level scan closer than
    SAFETY_RANGE_M, as (N, 2) arrays in the robot frame and in the world
    frame. Empty if the servo is not level."""
    if tel is None or abs(tel.pitch) > config.PITCH_TOL_RAD:
        return np.zeros((0, 2)), np.zeros((0, 2))
    P = sensors.scan_to_robot_xy(tel.scan)
    P = P[np.hypot(P[:, 0], P[:, 1]) < config.SAFETY_RANGE_M]
    c, s = math.cos(X[2]), math.sin(X[2])
    W = np.column_stack([X[0] + c * P[:, 0] - s * P[:, 1], X[1] + s * P[:, 0] + c * P[:, 1]])
    return P, W


def in_stop_zone(robot_xy):
    """True if a hit (robot frame) is in the rectangle in front of the robot."""
    if not len(robot_xy):
        return False
    x, y = robot_xy[:, 0], robot_xy[:, 1]
    return bool(np.any((x > 0) & (x < config.STOP_ZONE_LENGTH_M) & (np.abs(y) < config.STOP_ZONE_HALF_WIDTH_M)))


def path_blocked(grid, X, path, idx):
    """True if the rest of the path (from the robot to the waypoint idx,
    then to the end) crosses a blocked cell. If the robot stands inside the
    grown zone of an obstacle, the blocked cells it crosses to leave the
    zone do not count, but an obstacle cell always does."""
    hard = grid.obstacle | grid.extra_obstacle
    pts = [list(X[:2])] + [list(p) for p in path[idx:]]
    leaving = True                                  # still in the blocked zone the robot started in
    for a, b in zip(pts[:-1], pts[1:]):
        n = max(1, int(math.ceil(math.hypot(b[0] - a[0], b[1] - a[1]) / (grid.res / 4.0))))
        for k in range(n + 1):
            x, y = a[0] + k / n * (b[0] - a[0]), a[1] + k / n * (b[1] - a[1])
            i, j = grid.cell_of(x, y)
            if not grid.in_bounds(i, j) or hard[i, j]:
                return True
            if not grid.blocked[i, j]:
                leaving = False
            elif not leaving:
                return True
    return False


# =====================================================================
# UNIT TESTS
# =====================================================================
def _scan_with(bearing_deg, r):
    """A scan with one return, at a bearing (deg, CCW, robot frame) and range r."""
    scan = np.zeros(config.LIDAR_N_BEAMS)
    k = int(round(config.LIDAR_ANGLE_SIGN * bearing_deg / 360.0 * config.LIDAR_N_BEAMS)) % config.LIDAR_N_BEAMS
    scan[k] = r
    return sensors.Telemetry(0, 0, 0.0, scan)


def unit_test_1():
    """Stop zone: a hit close in front halts, a hit on the side, behind or far does not."""
    X = [0.0, 0.0, 0.0]
    hit = lambda b, r: in_stop_zone(level_scan_points(_scan_with(b, r), X)[0])
    return hit(0, 0.16) and not hit(90, 0.16) and not hit(180, 0.16) and not hit(0, 0.5)


def unit_test_2():
    """World frame: a hit 1 m in front of a robot at (1, 1) facing +y is at (1, 2).
    A tilted scan is ignored."""
    P, W = level_scan_points(_scan_with(0, 1.0), [1.0, 1.0, math.pi / 2])
    tel = _scan_with(0, 1.0)
    tel.pitch = math.radians(10)
    return np.allclose(W, [[1.0 - config.LIDAR_OFFSET_Y_M, 2.0 + config.TILT_AXIS_X_M]]) and len(level_scan_points(tel, [0, 0, 0])[0]) == 0


def unit_test_3():
    """A new obstacle on the path: path_blocked is False before, True after."""
    from grid2d import Grid2D
    grid = Grid2D(lo=(0.0, 0.0), shape=(30, 30), res=0.10)
    grid.forced_free[:] = True
    grid.rebuild()
    path = [[0.25, 1.55], [2.55, 1.55]]
    ok = not path_blocked(grid, [0.25, 1.55, 0.0], path, 1)
    grid.add_obstacle_points([[1.55, 1.55]])
    ok &= path_blocked(grid, [0.25, 1.55, 0.0], path, 1)
    ok &= not path_blocked(grid, [1.95, 1.55, 0.0], path, 1)        # already past it
    return bool(ok)


def run_unit_tests():
    tests = [unit_test_1, unit_test_2, unit_test_3]
    n_passed = 0
    for test in tests:
        passed = test()
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    return n_passed == len(tests)


if __name__ == "__main__":
    print("=== safety unit tests ===")
    run_unit_tests()
