"""
ROB-UY 3303 - Final project: the controller (waypoint following)
Run the unit tests with:   python controller.py

The robot follows a path [[x, y], ...] waypoint by waypoint:
  - heading error larger than TURN_IN_PLACE_RAD: stop and turn on the spot
  - otherwise drive forward and steer toward the waypoint
The robot speeds (v, w) become wheel speeds (rad/s) here, then PWM and
pulses in motors.py.
"""
import math

import config
from odometry import wrap_angle


def get_wheel_velocities(v, w):
    """Robot speeds (v m/s, w rad/s) -> wheel speeds (phi_dot_l, phi_dot_r) in rad/s."""
    L = config.WHEELBASE_M / 2.0
    return (v - w * L) / config.WHEEL_RADIUS_M, (v + w * L) / config.WHEEL_RADIUS_M


def turn_controller(theta_des, X):
    """Turn on the spot to the heading theta_des. Returns (v, w, done)."""
    e = wrap_angle(theta_des - X[2])
    if abs(e) < config.HEADING_TOL_RAD:
        return 0.0, 0.0, True
    w = max(config.W_MIN_RAD_S, min(config.W_MAX_RAD_S, config.K_W * abs(e)))
    return 0.0, math.copysign(w, e), False


def path_tracking_controller(path, idx, X):
    """path = [[x, y], ...], idx = index of the waypoint the robot is going
    to, X = pose [x, y, theta]. Returns (v, w, idx, done): the robot speeds,
    the new waypoint index, and done = True at the last waypoint."""
    while idx < len(path):
        tol = config.GOAL_TOL_M if idx == len(path) - 1 else config.WAYPOINT_TOL_M
        if math.hypot(path[idx][0] - X[0], path[idx][1] - X[1]) >= tol:
            break
        idx += 1
    if idx >= len(path):
        return 0.0, 0.0, idx, True
    dx, dy = path[idx][0] - X[0], path[idx][1] - X[1]
    dist = math.hypot(dx, dy)
    e = wrap_angle(math.atan2(dy, dx) - X[2])
    if abs(e) > config.TURN_IN_PLACE_RAD:
        w = max(config.W_MIN_RAD_S, min(config.W_MAX_RAD_S, config.K_W * abs(e)))
        return 0.0, math.copysign(w, e), idx, False
    v = max(config.V_MIN_M_S, min(config.V_MAX_M_S, config.K_V * dist)) * math.cos(e)
    w = max(-config.W_MAX_RAD_S, min(config.W_MAX_RAD_S, config.K_W * e))
    return v, w, idx, False


# =====================================================================
# UNIT TESTS
# =====================================================================
def _simulate(path, X, max_ticks=3000):
    """Perfect robot (no slip) following a path. Returns (X, ticks, done)."""
    idx = 1
    for tick in range(max_ticks):
        v, w, idx, done = path_tracking_controller(path, idx, X)
        if done:
            return X, tick, True
        X = [X[0] + v * config.DT * math.cos(X[2] + w * config.DT / 2),
             X[1] + v * config.DT * math.sin(X[2] + w * config.DT / 2), wrap_angle(X[2] + w * config.DT)]
    return X, max_ticks, False


def unit_test_1():
    """Wheel speeds: straight = same speed, turn on the spot = opposite
    speeds, a left turn = right wheel faster."""
    l, r = get_wheel_velocities(0.1, 0.0)
    ok = abs(l - r) < 1e-12 and abs(l - 0.1 / config.WHEEL_RADIUS_M) < 1e-12
    l, r = get_wheel_velocities(0.0, 1.0)
    ok &= abs(l + r) < 1e-12 and r > 0
    l, r = get_wheel_velocities(0.1, 0.5)
    ok &= r > l > 0
    return bool(ok)


def unit_test_2():
    """A path with a corner: the robot reaches the last waypoint."""
    path = [[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]
    X, ticks, done = _simulate(path, [0.0, 0.0, 0.0])
    return done and math.hypot(X[0] - 1.0, X[1] - 1.0) < config.GOAL_TOL_M and ticks * config.DT < 40.0


def unit_test_3():
    """A goal behind the robot: it turns on the spot first (no forward
    motion while the heading error is large)."""
    v, w, _, _ = path_tracking_controller([[0.0, 0.0], [-1.0, 0.0]], 1, [0.0, 0.0, 0.0])
    X, _, done = _simulate([[0.0, 0.0], [-1.0, 0.0]], [0.0, 0.0, 0.0])
    return v == 0.0 and abs(w) >= config.W_MIN_RAD_S and done and math.hypot(X[0] + 1.0, X[1]) < config.GOAL_TOL_M


def unit_test_4():
    """Turn on the spot: toward the target heading by the short side, done
    inside the tolerance."""
    _, w1, d1 = turn_controller(math.radians(170), [0, 0, math.radians(-170)])
    _, w2, d2 = turn_controller(0.0, [0, 0, math.radians(2)])
    return w1 < 0 and not d1 and w2 == 0.0 and d2


def run_unit_tests():
    tests = [unit_test_1, unit_test_2, unit_test_3, unit_test_4]
    n_passed = 0
    for test in tests:
        passed = test()
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    return n_passed == len(tests)


if __name__ == "__main__":
    print("=== controller unit tests ===")
    run_unit_tests()
