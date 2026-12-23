# Values still to fill in

Every value below is a placeholder or an estimate. Line numbers are correct as
of 2026-12-10; they shift when the files are edited, so if a line does not
match, search the file for the variable name. In `config.py` every
placeholder is also tagged with the word `MEASURE`.

## Needed to run at all (2D, no servo)

| Variable | File : line | Now | What to put |
|---|---|---|---|
| `TICKS_PER_REV_LEFT` | `config.py:20` | 1440.0 (estimate) | Encoder A counts per wheel turn, from Lab 2 |
| `TICKS_PER_REV_RIGHT` | `config.py:21` | 1440.0 (estimate) | Encoder B counts per wheel turn, from Lab 2 |
| `WHEEL_RADIUS_M` | `config.py:22` | 0.0381 (from a comment in `lab_5.py`) | Measured wheel radius |
| `WHEELBASE_M` | `config.py:23` | 0.175 (from a comment in `lab_5.py`) | Measured distance between the wheels |
| `ROBOT_HEIGHT_M` | `config.py:25` | 0.25 (estimate) | Height of the top of the robot, lidar included |
| `TILT_AXIS_Z_M` | `config.py:63` | 0.17 (estimate) | See the note on lidar height below |
| `LIDAR_ARM_M` | `config.py:64` | 0.03 (estimate) | See the note on lidar height below |
| `"real_arena"` room | `map_final.py:69` | (-0.5, -0.5, 2.5, 2.5) | The walls of the real arena, measured from the robot start pose: (x0, y0, x1, y1) |
| `ACTIVE_MAP` | `map_final.py:76` | "test_room" | "real_arena" when running on the robot (or select it in the GUI) |

Lidar height without the servo: only the sum matters. `LIDAR_HEIGHT_M`
(`config.py:65`) is `TILT_AXIS_Z_M + LIDAR_ARM_M`, now 0.20 m. Measure
the height of the lidar's scan plane above the floor and set the two
values so they add up to it (for example put it all in `TILT_AXIS_Z_M`
and 0 in `LIDAR_ARM_M`). It must be between 0.05 m and `ROBOT_HEIGHT_M`.

## Needed for the servo (3D)

| Variable | File : line | Now | What to put |
|---|---|---|---|
| `USE_SERVO` | `config.py:76` | False | True once the servo is mounted and wired |
| `SERVO_PIN` | `ESP32_final/ESP32_final.ino:60` | 17 (a free pin) | The ESP32 pin of the servo signal wire |
| `SERVO_CENTER_US` | `ESP32_final/ESP32_final.ino:61` | 1500 | Pulse width where the lidar is level (trim with a level) |
| `SERVO_US_PER_DEG` | `ESP32_final/ESP32_final.ino:62` | 11.11 | Microseconds per degree of the servo |
| `SERVO_DIR` | `ESP32_final/ESP32_final.ino:63` | 1 | -1 if a positive pitch tilts the front of the lidar down |
| `SERVO_MIN_CDEG` | `ESP32_final/ESP32_final.ino:64` | -4500 | Lowest pitch in 1/100 deg; keep equal to `PITCH_MIN_RAD` |
| `SERVO_MAX_CDEG` | `ESP32_final/ESP32_final.ino:65` | 4500 | Highest pitch in 1/100 deg; keep equal to `PITCH_MAX_RAD` |
| `SERVO_SETTLE_MS` | `ESP32_final/ESP32_final.ino:66` | 150 | Time the servo needs to move one step and stop shaking |
| `TILT_AXIS_X_M` | `config.py:62` | -0.017 (the lab lidar offset) | Tilt axis position, forward of the wheel axle |
| `TILT_AXIS_Z_M` | `config.py:63` | 0.17 (estimate) | Height of the tilt axis above the floor |
| `LIDAR_ARM_M` | `config.py:64` | 0.03 (estimate) | Lidar scan plane above the tilt axis, when level |
| `PITCH_MIN_RAD` | `config.py:83` | -45 deg | Lowest pitch the mount allows without the beam hitting the robot |
| `PITCH_MAX_RAD` | `config.py:84` | +45 deg | Highest pitch the mount allows |

## Taken from the lab code: expected to be correct, to be verified

| Variable | File : line | Now | Note |
|---|---|---|---|
| `LIDAR_OFFSET_ANGLE_DEG` | `config.py:55` | 0.0 | Lidar angle 0 = robot forward. Changes if the lidar is mounted turned |
| `LIDAR_OFFSET_X_M` | `config.py:56` | -0.017 | Lidar position, forward. From `gui_5.py`, for the flat lab mount |
| `LIDAR_OFFSET_Y_M` | `config.py:57` | -0.005 | Lidar position, left. From `gui_5.py`, for the flat lab mount |
| `LIDAR_RX_PIN`, `LIDAR_TX_PIN`, `LIDAR_MOTOR_PIN` | `ESP32_final/ESP32_final.ino:55-57` | 34, 18, 13 | Same as the Lab 2 firmware |
| Lidar baud rate | `ESP32_final/ESP32_final.ino:149` | 115200 | Same as the Lab 2 firmware |
| WiFi name and password | `ESP32_final/ESP32_final.ino:34-35` | Robot_WiFi / 12345678 | Same as the Lab 2 firmware |
| `UDP_IP` | `sensors.py:107` | 192.168.4.1 | Same as the lab GUIs |

## Tuned values, not measured on the robot

| Variable | File : line | Now | Note |
|---|---|---|---|
| `MIN_PWM_GROUND` | `config.py:35` | 110 | Smallest PWM sent. The lab used 95; raised for margin above the drop-off at 85-90 |
| `LIDAR_N_BEAMS` | `config.py:53` | 500 | Scan resolution. Must equal `SCAN_BINS` in the sketch (`ESP32_final.ino:69`) |
| `SERVO_SETTLE_TICKS` | `config.py:86` | 2 | Control ticks to wait at each sweep step |

The motor calibration is not missing: `pwm_calibration_20261015_214904.csv`
in this folder is loaded automatically (the newest `pwm_calibration_*.csv`
wins).
