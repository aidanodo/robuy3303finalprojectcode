"""
ROB-UY 3303 - Final project: the simulated robot, lidar and room
Run the unit tests with:   python sim.py

SimRobot has the same step(pwm_a, pwm_b, pitch) -> Telemetry as the real
robot link (sensors.UdpRobot), so the rest of the code does not know the
difference. Each step is one control tick (config.DT).

The room (map_final.py) is a rectangle with a floor, 4 walls, a ceiling
and axis-aligned boxes. The fake lidar casts its 500 beams against them
in 3D, with the lidar tilted by the servo.

The simulated wheels are not perfect (as in the lab simulator): they slip
at random and the right wheel is a little bigger than measured, so the
odometry drifts away from the true pose.
"""
import math
import random

import numpy as np

import config
import map_final
import motors
import sensors
from odometry import wrap_angle


class World:
    def __init__(self, name):
        m = map_final.MAPS[name]
        self.name = name
        self.room = tuple(m["room"])                # (x0, y0, x1, y1)
        self.height = m["height"]
        self.boxes = [tuple(b) for b in m["boxes"]] # (x0, y0, z0, x1, y1, z1)

    def raycast(self, origins, dirs):
        """Distance (m) to the closest surface along each ray. origins and
        dirs are (N, 3) arrays (dirs = unit vectors). The origins must be
        inside the room."""
        o = np.asarray(origins, dtype=float)
        d = np.asarray(dirs, dtype=float)
        d = np.where(d == 0.0, 1e-12, d)
        # the room, seen from inside: the ray leaves it through the far side of each axis
        lo = np.array([self.room[0], self.room[1], 0.0])
        hi = np.array([self.room[2], self.room[3], self.height])
        best = np.min((np.where(d > 0, hi, lo) - o) / d, axis=1)
        # the boxes: slab test
        for x0, y0, z0, x1, y1, z1 in self.boxes:
            t1 = (np.array([x0, y0, z0]) - o) / d
            t2 = (np.array([x1, y1, z1]) - o) / d
            t_near = np.max(np.minimum(t1, t2), axis=1)
            t_far = np.min(np.maximum(t1, t2), axis=1)
            hit = (t_near <= t_far) & (t_near > 0)
            best = np.where(hit & (t_near < best), t_near, best)
        return best

    def robot_in_collision(self, x, y):
        """True if the robot body (a cylinder) at (x, y) touches a wall or a box."""
        r = config.ROBOT_RADIUS_M
        x0, y0, x1, y1 = self.room
        if not (x0 + r < x < x1 - r and y0 + r < y < y1 - r):
            return True
        for bx0, by0, bz0, bx1, by1, bz1 in self.boxes:
            if bz0 >= config.ROBOT_HEIGHT_M:
                continue                            # the robot fits under it
            cx, cy = max(bx0, min(x, bx1)), max(by0, min(y, by1))
            if math.hypot(x - cx, y - cy) < r:
                return True
        return False

    def surface_distance(self, P):
        """Distance (m) from each point (N, 3) to the closest surface of the
        room (floor, walls, ceiling) or of a box. The ground truth of the metrics."""
        P = np.asarray(P, dtype=float)
        x0, y0, x1, y1 = self.room
        best = np.minimum.reduce([np.abs(P[:, 2]), np.abs(P[:, 2] - self.height),
                                  np.abs(P[:, 0] - x0), np.abs(P[:, 0] - x1),
                                  np.abs(P[:, 1] - y0), np.abs(P[:, 1] - y1)])
        for box in self.boxes:
            lo, hi = np.array(box[:3]), np.array(box[3:])
            outside = np.linalg.norm(np.maximum(np.maximum(lo - P, P - hi), 0.0), axis=1)
            inside = np.min(np.minimum(P - lo, hi - P), axis=1)          # > 0 inside the box
            best = np.minimum(best, np.where(inside > 0, inside, outside))
        return best


def sim_pwm_to_speed(wheel, pwm):
    """True speed (rad/s) of a simulated wheel on the ground: the
    calibration table (measured with the robot lifted), but slower."""
    if abs(pwm) < config.SIM_MIN_PWM:
        return 0.0
    return motors.pwm_to_speed(wheel, max(-255, min(255, pwm))) * config.SIM_GROUND_SPEED_FACTOR[wheel]


def sim_breakaway(pwm):
    """Time (s) a stopped wheel needs before it starts to turn: shorter at a higher PWM."""
    return config.SIM_BREAKAWAY_S * 0.5 ** ((abs(pwm) - config.SIM_MIN_PWM) / 30.0)


class SimRobot:
    def __init__(self, name=map_final.ACTIVE_MAP, seed=0):
        self.world = World(name)
        self.true_state = list(map_final.MAPS[name]["start"])
        self.enc_a = 0.0
        self.enc_b = 0.0
        self.pitch = 0.0
        self.collisions = 0             # number of times the robot hit something
        self.in_collision = False
        self.drive_time = [0.0, 0.0]    # s each wheel has been driven since it last stopped
        self.rng =np.random.default_rng(seed)
        self.random = random.Random(seed)

    def step(self, pwm_a, pwm_b, pitch, en_a=1, en_b=1, on_a=None, on_b=None):
        """One control tick. on_a, on_b = time (s) each PWM is applied
        during the tick (a pulse); None = the whole tick."""
        on_a = config.DT if on_a is None else on_a
        on_b = config.DT if on_b is None else on_b
        wl_on = sim_pwm_to_speed("L", pwm_a) if en_a else 0.0
        wr_on = sim_pwm_to_speed("R", pwm_b) if en_b else 0.0
        n = 20
        h = config.DT / n
        for k in range(n):
            t_mid = (k + 0.5) * h
            wl = wl_on if t_mid < on_a else 0.0
            wr = wr_on if t_mid < on_b else 0.0
            # static friction: a wheel that was stopped needs a moment to start
            self.drive_time[0] = self.drive_time[0] + h if wl != 0.0 else 0.0
            self.drive_time[1] = self.drive_time[1] + h if wr != 0.0 else 0.0
            if self.drive_time[0] < sim_breakaway(pwm_a):
                wl = 0.0
            if self.drive_time[1] < sim_breakaway(pwm_b):
                wr = 0.0
            self.enc_a += wl * h * config.TICKS_PER_REV_LEFT / (2 * math.pi)
            self.enc_b += wr * h * config.TICKS_PER_REV_RIGHT / (2 * math.pi)
            dl = wl * h * config.WHEEL_RADIUS_M * (1 + self.random.gauss(0, config.SIM_WHEEL_SLIP))
            dr = (wr * h * config.WHEEL_RADIUS_M * config.SIM_RIGHT_WHEEL_SCALE
                  * (1 + self.random.gauss(0, config.SIM_WHEEL_SLIP)))
            ds, dth = (dl + dr) / 2, (dr - dl) / config.WHEELBASE_M
            x, y, th = self.true_state
            nx, ny = x + ds * math.cos(th + dth / 2), y + ds * math.sin(th + dth / 2)
            if self.world.robot_in_collision(nx, ny):
                if not self.in_collision:
                    self.collisions += 1
                self.in_collision = True
                nx, ny = x, y                       # blocked: the wheels slip on the spot
            else:
                self.in_collision = False
            self.true_state = [nx, ny, wrap_angle(th + dth)]
        self.pitch = max(config.PITCH_MIN_RAD, min(config.PITCH_MAX_RAD, pitch))
        return sensors.Telemetry(int(round(self.enc_a)), int(round(self.enc_b)), self.pitch, self.scan(),
                                 self.collisions, list(self.true_state))

    def scan(self):
        """One scan of the fake lidar at the current true pose and pitch."""
        X = self.true_state
        o = sensors.robot_to_world(sensors.lidar_origin(self.pitch), X)
        d = sensors.robot_to_world(sensors.beam_directions(self.pitch), [0.0, 0.0, X[2]])
        r = self.world.raycast(np.tile(o, (len(d), 1)), d)
        r = r + self.rng.normal(0.0, config.SIM_LIDAR_NOISE_M, len(r))
        return np.where((r > 0.02) & (r < config.LIDAR_MAX_RANGE_M), r, 0.0)


# =====================================================================
# UNIT TESTS
# =====================================================================
def unit_test_1():
    """Ray casting in the empty room: walls, floor and ceiling at the right distances."""
    w = World("empty_room")                         # x -1..4, y -1..3, ceiling 2.4
    o = np.tile([0.0, 0.0, 0.2], (6, 1))
    d = np.array([[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]], dtype=float)
    return np.allclose(w.raycast(o, d), [4.0, 1.0, 3.0, 1.0, 2.2, 0.2])


def unit_test_2():
    """Ray casting in the test room: the partition wall, over the low box, under the shelf."""
    w = World("test_room")
    o = np.array([[0.0, 0.0, 0.2], [2.5, -0.2, 0.2], [2.5, -0.2, 0.05], [0.0, 1.5, 0.2]])
    d = np.array([[1.0, 0, 0], [1.0, 0, 0], [1.0, 0, 0], [-1.0, 0, 0]])
    return np.allclose(w.raycast(o, d), [2.0, 1.5, 0.5, 1.0])


def unit_test_3():
    """A level scan in the empty room from the start pose sees the 4 walls."""
    robot = SimRobot("empty_room")
    tel = robot.step(0, 0, 0.0)
    n = config.LIDAR_N_BEAMS
    front, right, back, left = tel.scan[0], tel.scan[n // 4], tel.scan[n // 2], tel.scan[3 * n // 4]
    ok = np.allclose([front, right, back, left], [4.0, 1.0, 1.0, 3.0], atol=0.05)
    ok &= tel.enc_a == 0 and tel.enc_b == 0 and tel.collisions == 0
    return bool(ok)


def unit_test_4():
    """Driving blind at full speed: the robot never goes through a wall or
    a box, and the collisions are counted."""
    robot = SimRobot("test_room")
    for _ in range(300):
        robot.step(255, 190, 0.0)       # about straight: the left wheel is slower on the ground
        if robot.world.robot_in_collision(*robot.true_state[:2]):
            return False
    return robot.collisions >= 1 and math.hypot(*robot.true_state[:2]) > 1.0


def unit_test_5():
    """Ground truth distance: on a wall 0, in the middle of the room far, on a box 0."""
    w = World("test_room")
    d = w.surface_distance([[4.0, 1.0, 1.0], [1.0, 0.5, 1.0], [3.2, -0.2, 0.12], [0.75, 1.5, 0.5]])
    return np.allclose(d, [0.0, 1.0, 0.0, 0.2])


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
    print("=== sim unit tests ===")
    run_unit_tests()
