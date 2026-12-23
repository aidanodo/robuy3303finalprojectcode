"""
ROB-UY 3303 - Final project: wheel speed (rad/s) -> PWM
Run the unit tests with:   python motors.py

Same method as the lab GUIs (gui_5.py):
  - the newest pwm_calibration_*.csv of this folder (made by CALIBRATE PWM
    in the lab GUI, robot lifted) is loaded as a table PWM -> wheel speed
  - a wheel speed is turned into a PWM by interpolating in that table
  - the motors do not turn below a certain PWM. Speeds too low for the
    wheel are sent as short PULSES of MIN_PWM_GROUND, so the average speed
    is the one requested: (pwm, time on) for each 100 ms tick
  - WheelControl adds what the lab GUI does on top: a soft start, a
    correction with the wheel speed measured by the encoders (the wheels
    are slower on the ground than lifted), and a kick for a stuck wheel
"""
import csv
import glob
import math
import os

import config

cal_table = {}                  # (wheel, sign) -> [(pwm, speed), ...] sorted by pwm, |values|
cal_file_loaded = None


def load_calibration(folder=None):
    """Loads the newest pwm_calibration_*.csv of this folder. The speeds are
    made non-decreasing with the PWM (the measurements are noisy).
    Returns True if a file was loaded."""
    global cal_table, cal_file_loaded
    folder = folder or os.path.dirname(os.path.abspath(__file__))
    files = sorted(glob.glob(os.path.join(folder, "pwm_calibration_*.csv")))
    if not files:
        return False
    rows = []
    with open(files[-1]) as f:
        for r in csv.DictReader(f):
            rows.append((int(r["pwm"]), float(r["phi_dot_left_rad_s"]), float(r["phi_dot_right_rad_s"])))
    cal_table = {}
    for wheel, col in (("L", 1), ("R", 2)):
        for sign in (1, -1):
            pts = sorted((abs(r[0]), abs(r[col])) for r in rows if r[0] * sign > 0 or r[0] == 0)
            mono, best = [], 0.0
            for pwm, sp in pts:
                best = max(best, sp)
                mono.append((pwm, best))
            cal_table[(wheel, sign)] = mono
    cal_file_loaded = os.path.basename(files[-1])
    return True


def _interp(x, xs, ys):
    """Linear interpolation of y at x (xs sorted)."""
    if x <= xs[0]:
        return ys[0]
    for i in range(1, len(xs)):
        if x <= xs[i]:
            if xs[i] == xs[i - 1]:
                return ys[i]
            return ys[i - 1] + (ys[i] - ys[i - 1]) * (x - xs[i - 1]) / (xs[i] - xs[i - 1])
    return ys[-1]


def pwm_to_speed(wheel, pwm):
    """PWM -> wheel speed (rad/s, robot lifted), from the calibration table."""
    if pwm == 0 or not cal_table:
        return 0.0
    t = cal_table[(wheel, 1 if pwm > 0 else -1)]
    return math.copysign(_interp(abs(pwm), [p for p, _ in t], [v for _, v in t]), pwm)


def speed_to_pwm(wheel, phi):
    """wheel = "L" or "R", phi = wheel speed (rad/s, with sign).
    Returns the PWM (int, -255..255, same sign as phi): the smallest PWM of
    the table that gives this speed. 0 if phi = 0 or no table."""
    if phi == 0 or not cal_table:
        return 0
    t = cal_table[(wheel, 1 if phi > 0 else -1)]
    target = abs(phi)
    for i, (pwm, speed) in enumerate(t):
        if speed >= target:
            if i == 0 or speed == t[i - 1][1]:
                out = pwm
            else:
                p0, s0 = t[i - 1]
                out = p0 + (pwm - p0) * (target - s0) / (speed - s0)
            return int(math.copysign(min(255, int(math.ceil(out))), phi))
    return int(math.copysign(255, phi))             # faster than the wheel can turn


def min_steady_speed(wheel, sign):
    """Slowest speed (rad/s, lifted) the wheel turns at without pulses:
    its speed at MIN_PWM_GROUND."""
    return abs(pwm_to_speed(wheel, sign * config.MIN_PWM_GROUND))


def speed_to_pwm_command(wheel, phi):
    """Wheel speed (rad/s) -> (pwm, time on in s) for one control tick.
    Slower than the wheel can turn: a pulse of MIN_PWM_GROUND."""
    if abs(phi) < config.PHI_STOP or not cal_table:
        return 0, 0.0
    sign = 1 if phi > 0 else -1
    phi_min = min_steady_speed(wheel, sign)
    if abs(phi) >= phi_min:
        pwm = max(config.MIN_PWM_GROUND, min(255, abs(speed_to_pwm(wheel, phi))))
        return int(sign * pwm), config.DT
    on_time = max(abs(phi) / phi_min * config.DT, config.MIN_PULSE_S)
    return sign * config.MIN_PWM_GROUND, on_time


class WheelControl:
    """Wheel speeds wanted -> (pwm_a, pwm_b, on_a, on_b), every control tick."""

    def __init__(self):
        self.reset()

    def reset(self):
        self.phi_cmd_prev = [0.0, 0.0]      # soft start
        self.wheel_int = [0.0, 0.0]         # integral of the speed error
        self.last_phi_des = [0.0, 0.0]
        self.stall_count = [0, 0]

    def _correct(self, i, phi_des, phi_meas, cruising):
        """Soft start + wheel speed correction (proportional + integral)."""
        step = config.MAX_WHEEL_ACCEL * config.DT
        phi_des = max(self.phi_cmd_prev[i] - step, min(self.phi_cmd_prev[i] + step, phi_des))
        self.phi_cmd_prev[i] = phi_des
        if not cruising or abs(phi_des) < config.PHI_STOP:
            self.wheel_int[i] = 0.0
            return phi_des
        if phi_des * self.last_phi_des[i] < 0:
            self.wheel_int[i] = 0.0
        self.last_phi_des[i] = phi_des
        err = phi_des - phi_meas
        self.wheel_int[i] = max(-config.I_MAX, min(config.I_MAX, self.wheel_int[i] + err * config.DT))
        out = phi_des + config.KP_WHEEL * err + config.KI_WHEEL * self.wheel_int[i]
        return 0.0 if out * phi_des < 0 else out

    def _kick(self, i, pwm, on_time, phi_meas):
        """A wheel that got a command but does not turn gets a full tick of KICK_PWM."""
        if pwm != 0 and abs(phi_meas) < config.STALL_SPEED:
            self.stall_count[i] += 1
        else:
            self.stall_count[i] = 0
        if pwm != 0 and self.stall_count[i] >= config.STALL_TICKS:
            return int(math.copysign(max(abs(pwm), config.KICK_PWM), pwm)), config.DT
        return pwm, on_time

    def command(self, phi_l, phi_r, measured, cruising=True):
        """phi_l, phi_r = wheel speeds wanted (rad/s). measured = [left,
        right] speeds from the encoders. cruising=False: no speed
        correction (the last centimeters before a goal)."""
        if phi_l == 0.0 and phi_r == 0.0:
            self.reset()
            return 0, 0, 0.0, 0.0
        out = []
        for i, (wheel, phi) in enumerate((("L", phi_l), ("R", phi_r))):
            pwm, on = speed_to_pwm_command(wheel, self._correct(i, phi, measured[i], cruising))
            out.append(self._kick(i, pwm, on, measured[i]))
        return out[0][0], out[1][0], out[0][1], out[1][1]


if not load_calibration():
    print("[motors] No pwm_calibration_*.csv in this folder: the robot will not move. "
          "Copy one from the labs or run CALIBRATE PWM in the lab GUI.")


# =====================================================================
# UNIT TESTS
# =====================================================================
def unit_test_1():
    """The table: 4 curves, non-decreasing, 0 in the dead zone, signs kept."""
    if not cal_table:
        return False
    ok = set(cal_table) == {("L", 1), ("L", -1), ("R", 1), ("R", -1)}
    for t in cal_table.values():
        ok &= all(b[1] >= a[1] for a, b in zip(t[:-1], t[1:])) and t[0][1] == 0.0 and t[-1][1] > 5.0
    ok &= pwm_to_speed("L", 0) == 0.0 and pwm_to_speed("L", 70) == 0.0
    ok &= pwm_to_speed("L", 150) > 0 > pwm_to_speed("R", -150)
    return bool(ok)


def unit_test_2():
    """Speed -> PWM -> speed gives the speed back (or just above), for both
    wheels and both directions; too fast = 255."""
    ok = True
    for wheel in "LR":
        for sign in (1, -1):
            for phi in (3.8, 4.5, 6.0, 7.5):
                pwm = speed_to_pwm(wheel, sign * phi)
                back = abs(pwm_to_speed(wheel, pwm))
                ok &= pwm * sign > 0 and phi - 1e-9 <= back < phi + 0.6
            ok &= speed_to_pwm(wheel, sign * 99.0) == sign * 255
    return bool(ok and speed_to_pwm("L", 0.0) == 0)


def unit_test_3():
    """Pulses: a slow speed is a short pulse of MIN_PWM_GROUND with the
    right average, a fast speed is a full tick at a higher PWM, a tiny
    speed is 0."""
    phi_min = min_steady_speed("L", 1)
    pwm, on = speed_to_pwm_command("L", phi_min / 2)
    ok = pwm == config.MIN_PWM_GROUND and abs(on - config.DT / 2) < 1e-9
    pwm, on = speed_to_pwm_command("R", -0.3)
    ok &= pwm == -config.MIN_PWM_GROUND and on == config.MIN_PULSE_S
    pwm, on = speed_to_pwm_command("L", phi_min + 2.0)
    ok &= pwm > config.MIN_PWM_GROUND and on == config.DT
    ok &= speed_to_pwm_command("L", 0.1) == (0, 0.0)
    return bool(ok)


def unit_test_4():
    """Margin: MIN_PWM_GROUND is above the PWM where each wheel starts to turn."""
    ok = True
    for t in cal_table.values():
        start = min(p for p, s in t if s > 0)
        ok &= config.MIN_PWM_GROUND >= start + 15 and config.KICK_PWM > config.MIN_PWM_GROUND
    return bool(ok)


def unit_test_5():
    """Wheel control: soft start, more PWM when the wheel is slower than
    wanted, a kick when it does not turn, reset on a stop."""
    wc = WheelControl()
    first = wc.command(6.0, 6.0, [0.0, 0.0])
    ok = wc.phi_cmd_prev[0] == config.MAX_WHEEL_ACCEL * config.DT < 6.0        # soft start
    for _ in range(10):
        slow = wc.command(6.0, 6.0, [4.0, 6.0])                               # left wheel too slow
    ok &= slow[0] > slow[1] - 5 and slow[0] > speed_to_pwm("L", 6.0)
    wc.reset()
    for _ in range(config.STALL_TICKS + 1):
        stuck = wc.command(1.0, 1.0, [0.0, 0.0])
    ok &= stuck[0] >= config.KICK_PWM and stuck[2] == config.DT
    ok &= wc.command(0.0, 0.0, [0.0, 0.0]) == (0, 0, 0.0, 0.0) and wc.wheel_int == [0.0, 0.0]
    return bool(ok and first[0] >= 0)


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
    print(f"=== motors unit tests (calibration: {cal_file_loaded}) ===")
    run_unit_tests()
    for wheel in "LR":
        for sign in (1, -1):
            print(f"  wheel {wheel} {'forward ' if sign > 0 else 'backward'}: slowest steady speed "
                  f"{min_steady_speed(wheel, sign):.2f} rad/s at PWM {config.MIN_PWM_GROUND} "
                  f"(= {min_steady_speed(wheel, sign) * config.WHEEL_RADIUS_M:.3f} m/s lifted)")
