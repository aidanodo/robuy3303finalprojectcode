"""
ROB-UY 3303 - Final project: wheel odometry (the Lab 2 motion model)
Run the unit tests with:   python odometry.py

Differential-drive pose X = [x, y, theta] from the encoder counts.
Encoder A = left wheel, encoder B = right wheel. theta in radians, + = CCW.
"""
import math

import config


def wrap_angle(a):
    """Angle in (-pi, pi]."""
    return math.atan2(math.sin(a), math.cos(a))


def get_wheel_rotation_left(enc_counts):
    """Encoder counts -> rotation of the left wheel (rad)."""
    return 2.0 * math.pi * enc_counts / config.TICKS_PER_REV_LEFT


def get_wheel_rotation_right(enc_counts):
    """Encoder counts -> rotation of the right wheel (rad)."""
    return 2.0 * math.pi * enc_counts / config.TICKS_PER_REV_RIGHT


def get_wheel_distance_left(rotation_rad):
    """Wheel rotation (rad) -> distance rolled by the left wheel (m)."""
    return config.WHEEL_RADIUS_M * rotation_rad


def get_wheel_distance_right(rotation_rad):
    """Wheel rotation (rad) -> distance rolled by the right wheel (m)."""
    return config.WHEEL_RADIUS_M * rotation_rad


def get_state_change(dist_right, dist_left):
    """Wheel distances (m) -> (ds, dtheta): distance driven by the robot
    center and change of heading."""
    return (dist_right + dist_left) / 2.0, (dist_right - dist_left) / config.WHEELBASE_M


def predict_robot_state(last_state, delta_enc_right, delta_enc_left):
    """Pose after the encoders counted delta_enc_* more ticks."""
    dist_l = get_wheel_distance_left(get_wheel_rotation_left(delta_enc_left))
    dist_r = get_wheel_distance_right(get_wheel_rotation_right(delta_enc_right))
    ds, dth = get_state_change(dist_r, dist_l)
    x, y, th = last_state
    return [x + ds * math.cos(th + dth / 2.0), y + ds * math.sin(th + dth / 2.0), wrap_angle(th + dth)]


class Odometry:
    """Keeps the pose. Call update(enc_a, enc_b) with the cumulative counts."""

    def __init__(self, X_0=(0.0, 0.0, 0.0)):
        self.X = list(X_0)
        self.prev = None                # last (enc_a, enc_b)
        self.path_length = 0.0          # m, distance driven by the robot center
        self.wheel_speeds = [0.0, 0.0]  # rad/s, measured over the last tick

    def update(self, enc_a, enc_b, dt=config.DT):
        if self.prev is not None:
            da, db = enc_a - self.prev[0], enc_b - self.prev[1]
            new = predict_robot_state(self.X, db, da)
            self.path_length += math.hypot(new[0] - self.X[0], new[1] - self.X[1])
            self.wheel_speeds = [get_wheel_rotation_left(da) / dt, get_wheel_rotation_right(db) / dt]
            self.X = new
        self.prev = (enc_a, enc_b)
        return self.X


# =====================================================================
# UNIT TESTS
# =====================================================================
def unit_test_1():
    """One wheel turn on both wheels: straight, one wheel circumference."""
    od = Odometry()
    od.update(0, 0)
    X = od.update(config.TICKS_PER_REV_LEFT, config.TICKS_PER_REV_RIGHT)
    d = 2 * math.pi * config.WHEEL_RADIUS_M
    return abs(X[0] - d) < 1e-9 and abs(X[1]) < 1e-9 and abs(X[2]) < 1e-9 and abs(od.path_length - d) < 1e-9


def unit_test_2():
    """Opposite wheels: a turn on the spot of 90 deg CCW, no translation."""
    arc = (math.pi / 2) * config.WHEELBASE_M / 2          # each wheel rolls L * angle
    ticks = arc / config.WHEEL_RADIUS_M / (2 * math.pi) * config.TICKS_PER_REV_LEFT
    od = Odometry()
    od.update(0, 0)
    X = od.update(-ticks, ticks)
    return abs(X[0]) < 1e-9 and abs(X[1]) < 1e-9 and abs(X[2] - math.pi / 2) < 1e-9


def unit_test_3():
    """A full circle of radius 0.5 m in 200 small steps comes back to the start."""
    od = Odometry()
    od.update(0, 0)
    L = config.WHEELBASE_M / 2
    a = b = 0.0
    for _ in range(200):
        dth = 2 * math.pi / 200
        a += (0.5 - L) * dth / config.WHEEL_RADIUS_M / (2 * math.pi) * config.TICKS_PER_REV_LEFT
        b += (0.5 + L) * dth / config.WHEEL_RADIUS_M / (2 * math.pi) * config.TICKS_PER_REV_RIGHT
        X = od.update(a, b)
    return math.hypot(X[0], X[1]) < 1e-6 and abs(X[2]) < 1e-6 and abs(od.path_length - math.pi) < 1e-3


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
    print("=== odometry unit tests ===")
    run_unit_tests()
