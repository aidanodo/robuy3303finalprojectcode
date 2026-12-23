"""
ROB-UY 3303 - Final project: sensors (lidar geometry and the robot link)
Run the unit tests with:   python sensors.py

TELEMETRY: what the robot (real or simulated) returns every control tick.
    enc_a, enc_b   cumulative encoder counts, left (A) and right (B)
    pitch          servo angle (rad), > 0 = the front of the scan plane is up
    scan           numpy array of LIDAR_N_BEAMS ranges (m), beam k at the lidar
                   angle k * 0.72 deg; 0 = no return
    collisions, true_pose    simulation only (None on the robot)

LIDAR GEOMETRY: scan_to_points turns one scan into world-frame points,
with the robot pose and the servo pitch.

ROBOT LINK: UdpRobot talks to the ESP32 like the lab GUIs (UDP, port 4010).
The firmware is ESP32_final/ESP32_final.ino (the Lab 2 firmware plus the
servo and a full scan). Protocol:
    command (text):   "M,enA,enB,pwmA,pwmB,pitch_centideg"
    reply (binary):   b"S" + int32 encA + int32 encB + int16 pitch_centideg
                      + uint16 n + n * uint16 range_mm      (little endian)
                      range k = closest return in the bin [k, k+1) * 360/n deg
    The pitch in a reply is the pitch of the scan in that reply: the
    firmware only publishes a scan taken with the servo still.
"""
import math
import socket
import struct

import numpy as np

import config


class Telemetry:
    def __init__(self, enc_a, enc_b, pitch, scan, collisions=None, true_pose=None):
        self.enc_a = enc_a
        self.enc_b = enc_b
        self.pitch = pitch
        self.scan = scan
        self.collisions = collisions
        self.true_pose = true_pose


# =====================================================================
# LIDAR GEOMETRY
# =====================================================================
def beam_angles():
    """Bearing (rad, counter-clockwise, robot frame) of each of the beams of a scan."""
    k = np.arange(config.LIDAR_N_BEAMS)
    return np.radians(config.LIDAR_OFFSET_ANGLE_DEG
                      + config.LIDAR_ANGLE_SIGN * k * 360.0 / config.LIDAR_N_BEAMS)


def beam_directions(pitch):
    """Unit vectors (N, 3) of the beams in the ROBOT frame, lidar tilted by pitch."""
    b = beam_angles()
    return np.column_stack([np.cos(b) * math.cos(pitch), np.sin(b), np.cos(b) * math.sin(pitch)])


def lidar_origin(pitch):
    """Position [x, y, z] of the lidar optical center in the ROBOT frame
    (z = 0 is the floor). It moves on a small circle when the servo tilts."""
    return np.array([config.TILT_AXIS_X_M - config.LIDAR_ARM_M * math.sin(pitch), config.LIDAR_OFFSET_Y_M,
                     config.TILT_AXIS_Z_M + config.LIDAR_ARM_M * math.cos(pitch)])


def robot_to_world(P, X):
    """Points (N, 3) or one point [x, y, z] from the robot frame to the
    world frame. X = robot pose [x, y, theta]."""
    P = np.asarray(P, dtype=float)
    c, s = math.cos(X[2]), math.sin(X[2])
    out = np.empty_like(P)
    out[..., 0] = X[0] + c * P[..., 0] - s * P[..., 1]
    out[..., 1] = X[1] + s * P[..., 0] + c * P[..., 1]
    out[..., 2] = P[..., 2]
    return out


def valid_returns(scan):
    """True for the beams with a usable range."""
    scan = np.asarray(scan, dtype=float)
    return (scan > config.LIDAR_MIN_RANGE_M) & (scan < config.LIDAR_MAX_RANGE_M)


def scan_to_points(scan, X, pitch):
    """One scan -> (origin, points): the lidar position [x, y, z] and the
    (M, 3) returns, both in the world frame. Invalid beams are dropped."""
    scan = np.asarray(scan, dtype=float)
    ok = valid_returns(scan)
    o = lidar_origin(pitch)
    P = o + scan[ok, None] * beam_directions(pitch)[ok]
    return robot_to_world(o, X), robot_to_world(P, X)


def scan_to_robot_xy(scan):
    """A LEVEL scan (pitch = 0) -> (M, 2) points [x, y] in the robot frame."""
    scan = np.asarray(scan, dtype=float)
    ok = valid_returns(scan)
    b = beam_angles()[ok]
    return np.column_stack([config.TILT_AXIS_X_M + scan[ok] * np.cos(b),
                            config.LIDAR_OFFSET_Y_M + scan[ok] * np.sin(b)])


# =====================================================================
# ROBOT LINK (ESP32 over UDP)
# =====================================================================
UDP_IP = "192.168.4.1"
UDP_PORT = 4010


class UdpRobot:
    """step(pwm_a, pwm_b, pitch) sends one command and returns the newest
    Telemetry received, or None if nothing arrived since the last call."""

    def __init__(self, ip=UDP_IP, port=UDP_PORT):
        self.addr = (ip, port)
        self.sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        self.sock.setblocking(False)

    def send(self, pwm_a, pwm_b, pitch, en_a=1, en_b=1):
        """Sends one command, without reading the reply."""
        msg = f"M,{int(en_a)},{int(en_b)},{int(pwm_a)},{int(pwm_b)},{int(round(math.degrees(pitch) * 100))}"
        try:
            self.sock.sendto(msg.encode("utf-8"), self.addr)
        except OSError:
            pass

    def step(self, pwm_a, pwm_b, pitch, en_a=1, en_b=1, on_a=None, on_b=None):
        """on_a, on_b (pulse lengths) are not used here: the GUI ends a
        pulse by calling send() again with that wheel at 0, as in the labs."""
        self.send(pwm_a, pwm_b, pitch, en_a, en_b)
        newest = None
        try:
            while True:
                data, _ = self.sock.recvfrom(4096)
                tel = decode_packet(data)
                if tel is not None:
                    newest = tel
        except (BlockingIOError, ConnectionResetError):
            pass
        return newest

    def close(self):
        self.sock.close()


def encode_packet(enc_a, enc_b, pitch, scan):
    """Telemetry -> bytes (what the firmware sends). Used by the unit test."""
    mm = np.clip(np.round(np.asarray(scan) * 1000.0), 0, 65535).astype("<u2")
    return (b"S" + struct.pack("<iihH", int(enc_a), int(enc_b), int(round(math.degrees(pitch) * 100)), len(mm))
            + mm.tobytes())


def decode_packet(data):
    """bytes -> Telemetry, or None if the packet is not a valid reply."""
    if len(data) < 13 or data[:1] != b"S":
        return None
    enc_a, enc_b, pitch_cdeg, n = struct.unpack("<iihH", data[1:13])
    if len(data) != 13 + 2 * n:
        return None
    scan = np.frombuffer(data, dtype="<u2", count=n, offset=13).astype(float) / 1000.0
    if n != config.LIDAR_N_BEAMS:           # another resolution: resample to our beams
        scan = scan[(np.arange(config.LIDAR_N_BEAMS) * n) // config.LIDAR_N_BEAMS]
    return Telemetry(enc_a, enc_b, math.radians(pitch_cdeg / 100.0), scan)


# =====================================================================
# UNIT TESTS
# =====================================================================
def unit_test_1():
    """Level scan: a return straight ahead at 2 m is 2 m in front of the
    lidar, at the lidar height."""
    scan = np.zeros(config.LIDAR_N_BEAMS)
    scan[0] = 2.0
    o, P = scan_to_points(scan, [1.0, 0.5, math.pi / 2], 0.0)       # robot facing +y
    ox, oy = 1.0 - config.LIDAR_OFFSET_Y_M, 0.5 + config.TILT_AXIS_X_M     # robot left = world -x
    ok = np.allclose(o, [ox, oy, config.LIDAR_HEIGHT_M])
    ok &= P.shape == (1, 3) and np.allclose(P[0], [ox, oy + 2.0, config.LIDAR_HEIGHT_M])
    return bool(ok)


def unit_test_2():
    """Pitch +30 deg: the front beam goes up, the back beam goes down, the
    side beams stay at the same height."""
    scan = np.zeros(config.LIDAR_N_BEAMS)
    front, side, back = 0, config.LIDAR_N_BEAMS // 4, config.LIDAR_N_BEAMS // 2
    scan[[front, side, back]] = 1.0
    pitch = math.radians(30.0)
    o, P = scan_to_points(scan, [0.0, 0.0, 0.0], pitch)
    dz = P[:, 2] - o[2]
    ok = np.allclose(dz, [0.5, 0.0, -0.5], atol=1e-9)
    ok &= np.allclose(np.linalg.norm(P - o, axis=1), 1.0)
    ok &= abs(P[1, 1] - o[1]) > 0.99 and (P[1, 1] < o[1]) == (config.LIDAR_ANGLE_SIGN < 0)   # clockwise lidar: beam 125 is on the right
    return bool(ok)


def unit_test_3():
    """Readings closer than the robot body or with no return are dropped."""
    scan = np.zeros(config.LIDAR_N_BEAMS)
    scan[:3] = [0.05, 1.0, 20.0]
    return len(scan_to_points(scan, [0, 0, 0], 0.0)[1]) == 1 and len(scan_to_robot_xy(scan)) == 1


def unit_test_4():
    """The UDP reply: encode then decode gives the same telemetry."""
    scan = np.round(np.random.default_rng(0).uniform(0, 12, config.LIDAR_N_BEAMS), 3)
    tel = decode_packet(encode_packet(-1234, 99999, math.radians(-12.5), scan))
    ok = tel is not None and tel.enc_a == -1234 and tel.enc_b == 99999
    ok &= abs(tel.pitch - math.radians(-12.5)) < 1e-9 and np.allclose(tel.scan, scan)
    ok &= decode_packet(b"ACK,1,2") is None
    return bool(ok)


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
    print("=== sensors unit tests ===")
    run_unit_tests()
