"""
ROB-UY 3303 - Final project: the stationary 3D sweep
Run the unit tests with:   python sweep.py

While the robot is stopped, the servo steps through the pitch range. At
each step we wait for the servo and for one full scan, then turn every
return (range, bearing, pitch) into a world-frame point with the robot pose.

Use:   sw = Sweep()
       every control tick:  pitch_cmd, done = sw.step(telemetry, pose)
       when done:           origins, points = sw.result()
"""
import math

import numpy as np

import config
import sensors


def sweep_pitches():
    """The servo angles (rad) of one sweep, from PITCH_MIN to PITCH_MAX.
    Without the servo: SCANS_PER_STOP_2D times 0 (level scans)."""
    if not config.USE_SERVO:
        return [0.0] * config.SCANS_PER_STOP_2D
    n = int(round((config.PITCH_MAX_RAD - config.PITCH_MIN_RAD) / config.SERVO_STEP_RAD))
    return [config.PITCH_MIN_RAD + k * config.SERVO_STEP_RAD for k in range(n + 1)]


def sweep_headings():
    """Number of sweeps at each stop (the robot turns in between). Without
    the servo one is enough: a level scan already sees all around."""
    return config.SWEEP_HEADINGS if config.USE_SERVO else 1


class Sweep:
    def __init__(self):
        self.pitches = sweep_pitches()
        self.i = 0                      # index of the pitch we are waiting for
        self.wait = 0                   # ticks spent at that pitch
        self.origins = []
        self.points = []

    def step(self, tel, X):
        """One control tick. tel = newest Telemetry, X = robot pose.
        Returns (pitch to command, done)."""
        if self.i >= len(self.pitches):
            return 0.0, True
        target = self.pitches[self.i]
        if tel is not None and abs(tel.pitch - target) < config.PITCH_TOL_RAD:
            self.wait += 1
        else:
            self.wait = 0
        if self.wait >= config.SERVO_SETTLE_TICKS:
            origin, P = sensors.scan_to_points(tel.scan, X, tel.pitch)
            self.origins.append(np.tile(origin, (len(P), 1)))
            self.points.append(P)
            self.i += 1
            self.wait = 0
            if self.i >= len(self.pitches):
                return 0.0, True
        return self.pitches[self.i], False

    def progress(self):
        """Fraction of the sweep done, 0 to 1."""
        return self.i / len(self.pitches)

    def result(self):
        """(origins, points): two (N, 3) arrays, the lidar position and the
        return of every beam of the sweep, in the world frame."""
        if not self.points:
            return np.zeros((0, 3)), np.zeros((0, 3))
        return np.vstack(self.origins), np.vstack(self.points)


# =====================================================================
# UNIT TESTS
# =====================================================================
def _run_sweep(name):
    from sim import SimRobot
    robot = SimRobot(name)
    sw = Sweep()
    tel, pitch, ticks = None, 0.0, 0
    while True:
        tel = robot.step(0, 0, pitch)
        pitch, done = sw.step(tel, [0.0, 0.0, 0.0])
        ticks += 1
        if done or ticks > 5000:
            return sw, ticks, robot


def unit_test_1():
    """The pitch list: 61 angles from -45 to +45 deg, 1.5 deg apart."""
    p = sweep_pitches()
    return len(p) == 61 and abs(p[0] - config.PITCH_MIN_RAD) < 1e-9 and abs(p[-1] - config.PITCH_MAX_RAD) < 1e-9


def unit_test_2():
    """A sweep in the simulated empty room: every point is on the floor, a
    wall or the ceiling (within the lidar noise), and the floor is seen."""
    sw, ticks, robot = _run_sweep("empty_room")
    origins, P = sw.result()
    ok = len(P) > 20000 and origins.shape == P.shape and ticks < 61 * (config.SERVO_SETTLE_TICKS + 2)
    ok &= float(np.max(robot.world.surface_distance(P))) < 6 * config.SIM_LIDAR_NOISE_M
    ok &= np.count_nonzero(np.abs(P[:, 2]) < 0.05) > 500                   # floor
    ok &= float(P[:, 2].max()) > 1.5                                       # high on the walls
    return bool(ok)


def unit_test_3():
    """The sweep goes into the voxel map: the wall 1 m behind the robot is
    occupied, the space in front of the robot is free. (The wall 4 m in
    front gets only about 1 hit per voxel in one sweep: not occupied yet.)"""
    import map_final
    from voxel_map import VoxelMap, FREE, OCCUPIED
    sw, _, _ = _run_sweep("empty_room")
    vm = VoxelMap(*map_final.arena("empty_room"))
    vm.insert_sweep(*sw.result())
    s = vm.states()
    i, j, k = vm.voxel_of([-1.0, 0.0, 0.5])                                # on the wall x = -1
    a, b, c = vm.voxel_of([2.0, 0.0, 0.25])
    return s[i, j, k] == OCCUPIED and s[a, b, c] == FREE


def unit_test_4():
    """Without the servo: a stop is a few level scans, all the points are
    at the lidar height, and the walls around are occupied in the map."""
    import map_final
    from voxel_map import VoxelMap, OCCUPIED
    config.USE_SERVO = False
    sw, ticks, _ = _run_sweep("empty_room")
    _, P = sw.result()
    vm = VoxelMap(*map_final.arena("empty_room"))
    vm.insert_sweep(*sw.result())
    s = vm.states()
    ok = sweep_pitches() == [0.0] * config.SCANS_PER_STOP_2D and sweep_headings() == 1
    ok &= np.allclose(P[:, 2], config.LIDAR_HEIGHT_M) and ticks < 30
    for wall in ([4.0, 0.0], [-1.0, 0.0], [1.0, 3.0], [1.0, -1.0]):
        ok &= s[tuple(vm.voxel_of(wall + [config.LIDAR_HEIGHT_M]))] == OCCUPIED
    return bool(ok)


def run_unit_tests():
    tests = [unit_test_1, unit_test_2, unit_test_3, unit_test_4]
    n_passed = 0
    saved = config.USE_SERVO
    for test in tests:
        config.USE_SERVO = True             # tests 1 to 3 are about the 3D sweep; test 4 turns it off
        passed = test()
        config.USE_SERVO = saved
        n_passed += passed
        print(f"  {test.__name__}: {'pass' if passed else 'FAIL'}  ({' '.join(test.__doc__.split(':')[0].split('.')[0].split())})")
    print(f"  {n_passed} / {len(tests)} tests passed")
    return n_passed == len(tests)


if __name__ == "__main__":
    print("=== sweep unit tests ===")
    run_unit_tests()
