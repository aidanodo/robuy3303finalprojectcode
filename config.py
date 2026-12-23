"""
ROB-UY 3303 - Final project: 3D lidar mapping and exploration - constants
Every module imports this file. Units: meters, seconds, radians.

Constants marked MEASURE are placeholders: replace them with the values of
the robot (same names as in the labs). Everything else is a starting
value that may be tuned.
"""
import math

# =====================================================================
# CONTROL LOOP
# =====================================================================
CONTROL_PERIOD_MS = 100             # same as the lab GUIs
DT = CONTROL_PERIOD_MS / 1000.0     # s

# =====================================================================
# ROBOT CONSTANTS (same names as gui_5.py / lab_5.py)
# =====================================================================
TICKS_PER_REV_LEFT = 1440.0         # MEASURE: left wheel (encoder A)
TICKS_PER_REV_RIGHT = 1440.0        # MEASURE: right wheel (encoder B)
WHEEL_RADIUS_M = 0.0381             # MEASURE: wheel radius r (m)
WHEELBASE_M = 0.175                 # MEASURE: distance between the wheels = 2L (m)
ROBOT_RADIUS_M = 0.10               # m, same as the labs
ROBOT_HEIGHT_M = 0.25               # MEASURE: m, top of the robot (lidar included)

# =====================================================================
# MOTORS: wheel speed -> PWM (motors.py, same method as gui_5.py)
# =====================================================================
# The table PWM -> wheel speed is the newest pwm_calibration_*.csv of this
# folder. In pwm_calibration_20261015 the wheels start to turn at PWM 85-90
# and the speed drops off very fast below 95. MIN_PWM_GROUND is kept well
# above that drop-off (and above the cut-off of 105 of the lab firmware):
# anything slower is sent as pulses of MIN_PWM_GROUND.
MIN_PWM_GROUND = 110                # smallest PWM ever sent to a wheel
MIN_PULSE_S = 0.02                  # s, shortest pulse
PHI_STOP = 0.2                      # rad/s, slower wheel commands = stop
KP_WHEEL = 0.2                      # wheel speed correction with the encoders
KI_WHEEL = 0.8
I_MAX = 2.0
MAX_WHEEL_ACCEL = 15.0              # rad/s^2, soft start
STALL_TICKS = 2                     # a wheel that does not turn for this many ticks gets a kick
STALL_SPEED = 0.5                   # rad/s
KICK_PWM = 125

# =====================================================================
# LIDAR (Slamtec C1) ON THE TILT SERVO
# =====================================================================
# The lidar turns around its own z axis (2D scan). The servo tilts the whole
# lidar around the robot y axis (left). pitch > 0: the FRONT of the scan
# plane goes UP (and the back goes down). pitch = 0: level, a 2D scan.
LIDAR_HZ = 10.0
LIDAR_N_BEAMS = 500                 # 360 deg / 0.72 deg
LIDAR_ANGLE_SIGN = -1               # the lidar measures angles clockwise (as in the labs)
LIDAR_OFFSET_ANGLE_DEG = 0.0        # as in gui_5.py
LIDAR_OFFSET_X_M = -0.017           # lidar position on the robot (forward), as in gui_5.py
LIDAR_OFFSET_Y_M = -0.005           # lidar position on the robot (left), as in gui_5.py
LIDAR_MIN_RANGE_M = 0.12            # closer readings hit the robot itself, as in gui_5.py
LIDAR_MAX_RANGE_M = 12.0
# The 3 values below are NOT in the lab code (the lab lidar is flat on the
# robot): placeholders until the servo mount is measured.
TILT_AXIS_X_M = LIDAR_OFFSET_X_M    # MEASURE: tilt axis, forward of the wheel axle (m)
TILT_AXIS_Z_M = 0.17                # MEASURE: tilt axis, above the floor (m)
LIDAR_ARM_M = 0.03                  # MEASURE: lidar optical center above the tilt axis (m)
LIDAR_HEIGHT_M = TILT_AXIS_Z_M + LIDAR_ARM_M     # 0.20 m when level

# =====================================================================
# SERVO ON / OFF
# =====================================================================
# False: NO SERVO, the lidar stays level and the robot maps in 2D only.
#   - a "sweep" is SCANS_PER_STOP_2D level scans, with no turn in between
#   - only the voxel layer at the lidar height is filled and explored
#   - anything lower or higher than the lidar plane is INVISIBLE: the robot
#     can drive into a low box or under-estimate an overhang
# True: the full 3D sweep described below.
USE_SERVO = False
SCANS_PER_STOP_2D = 5           # level scans per stop (a voxel needs 2 hits / 3 passes)
MIN_GAIN_VOXELS_2D = 8          # as MIN_GAIN_VOXELS below, for one layer of voxels

# =====================================================================
# SWEEP (stationary 3D scan)
# =====================================================================
PITCH_MIN_RAD = math.radians(-45.0)     # MEASURE: servo range
PITCH_MAX_RAD = math.radians(45.0)
SERVO_STEP_RAD = math.radians(1.5)      # 1.0 deg with VOXEL_M = 0.05
SERVO_SETTLE_TICKS = 2                  # control ticks to wait at each step (servo + one full scan)
PITCH_TOL_RAD = math.radians(0.3)
# The sides of the robot (along the tilt axis) are never tilted. The robot
# sweeps SWEEP_HEADINGS times at each stop, turning 180/SWEEP_HEADINGS deg
# in between (2: one sweep, turn 90 deg, one sweep).
SWEEP_HEADINGS = 2

# =====================================================================
# VOXEL MAP
# =====================================================================
VOXEL_M = 0.10                  # m, voxel edge (0.05 with a 1.0 deg servo step)
OCC_HITS = 2                    # a voxel is occupied if hits >= OCC_HITS
FREE_PASSES = 3                 # a voxel is free if passes >= FREE_PASSES and hits == 0
Z_MAX = 1.5                     # m, max height of interest
# The map starts half a voxel below the floor, so the floor returns (z ~ 0,
# with noise) land in the middle of the bottom voxel layer and not on the
# border between two layers. The arena (x, y) is in map_final.py.
Z_MIN = -VOXEL_M / 2.0

# =====================================================================
# 2D PLANNING GRID
# =====================================================================
C_SPACE_MARGIN_M = 0.05         # m, extra room for odometry and tracking error
INFLATE_M = ROBOT_RADIUS_M + C_SPACE_MARGIN_M
# Voxels between GRID_Z_LO_M and ROBOT_HEIGHT_M are collapsed into the grid.
# GRID_Z_LO_M skips the bottom voxel layer (the floor itself).
GRID_Z_LO_M = Z_MIN + VOXEL_M   # 0.05 m: obstacles lower than this are not seen
GRID_MIN_HITS = 1               # any hit in a column = blocked

# =====================================================================
# FRONTIERS AND VIEWPOINTS
# =====================================================================
FRONTIER_MAX_Z_M = 1.2          # m, frontiers above this height are ignored
MIN_CLUSTER_VOXELS = 8          # smaller frontier clusters are ignored
VP_MAX_CLUSTERS = 12            # only the biggest clusters get viewpoints
VP_SAMPLES_PER_CLUSTER = 6      # candidate poses sampled around each cluster
VP_MIN_DIST_M = 0.3             # candidates are this far from the cluster center ...
VP_MAX_DIST_M = 1.5             # ... at most
GAIN_RANGE_M = 4.0              # unknown voxels further than this do not count
GAIN_PITCH_STEP_RAD = math.radians(6.0)     # rays used to PREDICT what a sweep sees
GAIN_BEARING_STEP_RAD = math.radians(5.0)
GAIN_LAMBDA = 0.3               # 1/m: score = gain * exp(-GAIN_LAMBDA * path length)
MIN_GAIN_VOXELS = 30            # a viewpoint that shows fewer unknown voxels is not worth it
MAX_VISITS = 2                  # a cluster still there after this many visits is blacklisted
BLACKLIST_RADIUS_M = 0.3

# =====================================================================
# CONTROLLER (waypoint following)
# =====================================================================
# The slowest steady wheel speed is about 3.7 rad/s lifted (PWM 110), less
# on the ground: about 0.11 m/s. V_MAX_M_S is above it with some margin, so
# the robot cruises on a steady PWM. Slower motions (last centimeters,
# turns on the spot) are pulsed.
V_MAX_M_S = 0.18                # m/s
V_MIN_M_S = 0.04                # m/s
K_V = 1.0                       # 1/s, slows down in the last centimeters
W_MAX_RAD_S = 1.0               # rad/s
W_MIN_RAD_S = 0.45              # rad/s, slowest turn on the spot
K_W = 2.0                       # 1/s, turn rate per rad of heading error
TURN_IN_PLACE_RAD = math.radians(30.0)  # larger heading error: stop and turn
# Heading before a sweep. It can be loose: the sweep uses the pose the
# robot really has, the heading only decides which way the lidar tilts.
HEADING_TOL_RAD = math.radians(8.0)
NEAR_GOAL_DIST_M = 0.20         # m, closer to the last waypoint: no wheel speed correction
WAYPOINT_TOL_M = 0.06           # m, a waypoint is reached
GOAL_TOL_M = 0.04               # m, the last waypoint is reached
DRIVE_TIMEOUT_S = 120.0

# =====================================================================
# SAFETY (2D scans while driving)
# =====================================================================
STOP_ZONE_LENGTH_M = 0.18       # m in front of the robot CENTER
STOP_ZONE_HALF_WIDTH_M = 0.12   # m on each side
SAFETY_RANGE_M = 1.5            # only closer scan hits are added to the grid
MAX_HALTS_PER_TARGET = 3        # then the target is blacklisted

# =====================================================================
# SIMULATION (checkbox "Simulate robot", and python explorer.py)
# =====================================================================
SIM_LIDAR_NOISE_M = 0.01
SIM_WHEEL_SLIP = 0.02               # random, each wheel, each sub-step
SIM_RIGHT_WHEEL_SCALE = 1.003       # systematic: the right wheel is 0.3 % bigger than measured
# The simulated motors follow the calibration table, but as in the lab
# simulator they are slower on the ground than lifted, they do not start
# below SIM_MIN_PWM, and they need a moment to break away from standstill.
SIM_GROUND_SPEED_FACTOR = {"L": 0.75, "R": 0.90}
SIM_MIN_PWM = 95                    # PWM where the simulated motor starts on the ground
SIM_BREAKAWAY_S = 0.05              # s of drive lost to static friction at SIM_MIN_PWM
