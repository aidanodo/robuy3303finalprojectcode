"""
ROB-UY 3303 - Final project: 3D lidar mapping and exploration - robot GUI
Run:  python gui_final.py   (all the other .py files must be in the same folder)

The GUI runs the control loop every 100 ms, like the lab GUIs:
    telemetry -> explorer.tick() -> PWM and servo command -> robot
The robot is the simulator (checkbox "Simulate robot", sim.py) or the ESP32
over UDP (sensors.UdpRobot). All the logic is in explorer.py.

Poses are in meters from the origin (0, 0, 0): the robot start pose.
theta in radians, + = CCW. The rooms are in map_final.py, the constants
in config.py.
"""
import tkinter as tk
import time
import csv
import os
import sys
import math

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import config                    # the constants (same folder)
import map_final                 # the rooms (same folder)
import metrics
import sensors
from explorer import Explorer
from sim import SimRobot

DEAD_ZONE = 110                 # sliders: smaller PWM = 0
CONTROL_PERIOD_MS = config.CONTROL_PERIOD_MS

loop_after_id = None
timeout_counter = 0

# --- ROBOT, EXPLORER AND TELEMETRY ---
active_map = map_final.ACTIVE_MAP
explorer = Explorer(active_map)
robot = None                    # SimRobot or sensors.UdpRobot, see make_robot()
last_tel = None                 # newest Telemetry
data_updated = False
last_cmd = [0, 0, 0.0, 0.0, 0.0]    # pwm_a, pwm_b, pitch command, time on a, time on b (s)

# --- CSV RECORDING ---
recording_active = False
recording_start_time = 0.0
csv_file_handle = None
csv_writer = None

# --- METRICS SHOWN IN THE GUI ---
metrics_now = {}
metrics_version = -1
goal_xy = None


# =====================================================================
# ROBOT: SIMULATION OR ESP32
# =====================================================================
def make_robot():
    """New robot link (checkbox "Simulate robot") and new explorer: empty
    map, robot at the start pose."""
    global robot, explorer, last_tel, map_image_version, metrics_version, goal_xy
    cancel_pulses()
    if isinstance(robot, sensors.UdpRobot):
        robot.close()
    robot = SimRobot(active_map) if var_sim.get() else sensors.UdpRobot()
    explorer = Explorer(active_map, verbose=True)
    last_tel = None
    map_image_version = metrics_version = -1
    goal_xy = None
    fit_map_to_canvas()


def on_sim_toggle():
    stop_motors()
    make_robot()


def on_map_change(name):
    global active_map
    stop_motors()
    active_map = name
    make_robot()


def reset_all():
    """Button RESET: empty map, robot at the start pose."""
    stop_motors()
    make_robot()


# =====================================================================
# MAP DRAWING
# =====================================================================
MAP_W, MAP_H = 650, 500
SCALE = 100                     # pixels per meter (a 0.10 m cell = 10 pixels)
ORIGIN_PX = [150, 380]          # pixel of the world origin, set by fit_map_to_canvas

COLOR_UNKNOWN = (17, 17, 17)
COLOR_FREE = (58, 63, 75)
COLOR_C_SPACE = (90, 36, 44)        # free but too close to an obstacle (grown obstacles)
COLOR_OBSTACLE = (154, 154, 168)
COLOR_SAFETY = (230, 126, 34)       # cells added by the 2D scans while driving
COLOR_OVERHANG = (60, 90, 150)      # occupied only above the robot: it fits under

map_image = None
map_image_version = -1
map_image_view = None


def to_px(x, y):
    return ORIGIN_PX[0] + x * SCALE, ORIGIN_PX[1] - y * SCALE


def fit_map_to_canvas():
    """Centers the voxel map of the active room in the canvas."""
    vm = explorer.vm
    w, h = (vm.hi[0] - vm.lo[0]) * SCALE, (vm.hi[1] - vm.lo[1]) * SCALE
    ORIGIN_PX[0] = (MAP_W - w) / 2 - vm.lo[0] * SCALE
    ORIGIN_PX[1] = (MAP_H + h) / 2 + vm.lo[1] * SCALE


def height_colors(height, z_max):
    """Height (m) -> (..., 3) RGB: blue (low) -> green -> yellow -> red (high)."""
    t = np.clip(height / z_max, 0.0, 1.0)
    r = np.clip(4 * t - 2, 0, 1)
    g = np.clip(np.minimum(4 * t, 4 - 4 * t), 0, 1)
    b = np.clip(2 - 4 * t, 0, 1)
    return (np.stack([r, g, b], axis=-1) * 215 + 40).astype(np.uint8)


def build_map_image():
    """The map as an image, one colored square per grid cell.
    View "grid": what the planner uses. View "height": the highest occupied
    voxel of each column (the 3D map seen from above)."""
    vm, grid = explorer.vm, explorer.grid
    rgb = np.empty(grid.shape + (3,), dtype=np.uint8)
    rgb[:] = COLOR_UNKNOWN
    known_free = grid.known_free | grid.forced_free
    occ = vm.hits >= config.OCC_HITS
    if var_view.get() == "grid":
        rgb[known_free] = COLOR_FREE
        rgb[known_free & grid.blocked] = COLOR_C_SPACE
        rgb[occ[:, :, 1:].any(axis=2) & ~grid.obstacle] = COLOR_OVERHANG
        rgb[grid.extra_obstacle] = COLOR_SAFETY
        rgb[grid.obstacle] = COLOR_OBSTACLE
    else:
        rgb[known_free] = COLOR_FREE
        layers = (np.arange(1, vm.shape[2]) + 0.5) * vm.voxel + vm.lo[2]      # skip the floor layer
        top = (occ[:, :, 1:] * layers).max(axis=2)
        seen = occ[:, :, 1:].any(axis=2)
        rgb[seen] = height_colors(top, config.Z_MAX)[seen]
    cell = int(round(grid.res * SCALE))
    img = np.repeat(np.repeat(rgb.transpose(1, 0, 2)[::-1], cell, axis=0), cell, axis=1)
    header = f"P6 {img.shape[1]} {img.shape[0]} 255\n".encode()
    return tk.PhotoImage(data=header + img.tobytes(), format="PPM")


def draw_map():
    global map_image, map_image_version, map_image_view
    if map_image_version != explorer.map_version or map_image_view != var_view.get():
        map_image = build_map_image()
        map_image_version, map_image_view = explorer.map_version, var_view.get()
    canvas_map.delete("all")
    vm = explorer.vm
    canvas_map.create_image(*to_px(vm.lo[0], vm.hi[1]), image=map_image, anchor="nw")

    for m in range(int(math.ceil(vm.lo[0])), int(vm.hi[0]) + 1):
        px, py = to_px(m, vm.lo[1])
        canvas_map.create_line(px, py, px, py + 5, fill="#555577")
        canvas_map.create_text(px, py + 13, text=f"{m}m", fill="#555577", font=(MONO, 8))
    for m in range(int(math.ceil(vm.lo[1])), int(vm.hi[1]) + 1):
        px, py = to_px(vm.lo[0], m)
        canvas_map.create_line(px - 5, py, px, py, fill="#555577")
        canvas_map.create_text(px - 18, py, text=f"{m}m", fill="#555577", font=(MONO, 8))
    ox, oy = to_px(0, 0)
    canvas_map.create_line(ox - 8, oy, ox + 8, oy, fill="#555577")
    canvas_map.create_line(ox, oy - 8, ox, oy + 8, fill="#555577")

    if var_show_truth.get() and var_sim.get():
        x0, y0, x1, y1 = robot.world.room
        canvas_map.create_rectangle(*to_px(x0, y1), *to_px(x1, y0), outline="white", dash=(4, 3))
        for bx0, by0, bz0, bx1, by1, bz1 in robot.world.boxes:
            canvas_map.create_rectangle(*to_px(bx0, by1), *to_px(bx1, by0), outline="white", dash=(4, 3))

    if var_show_frontiers.get():
        for c in explorer.clusters:
            px, py = to_px(c.centroid[0], c.centroid[1])
            r = 3 + min(12, math.sqrt(c.size) / 2)
            ok = explorer.blacklist.cluster_ok(c.centroid)
            canvas_map.create_oval(px - r, py - r, px + r, py + r, outline="#A855F7" if ok else "#553366", width=2)
        for v in explorer.candidates:
            px, py = to_px(v.x, v.y)
            canvas_map.create_rectangle(px - 2, py - 2, px + 2, py + 2, fill="#A855F7", outline="")
        for x, y in explorer.blacklist.viewpoints:
            px, py = to_px(x, y)
            canvas_map.create_line(px - 4, py - 4, px + 4, py + 4, fill="#FF5555", width=2)
            canvas_map.create_line(px - 4, py + 4, px + 4, py - 4, fill="#FF5555", width=2)

    if len(explorer.odom_path) >= 2:
        pts = [c for p in explorer.odom_path for c in to_px(p[0], p[1])]
        canvas_map.create_line(*pts, fill="#FEE75C", width=1)

    X = explorer.pose
    if var_show_lidar.get() and last_tel is not None:
        _, P = sensors.scan_to_points(last_tel.scan, X, last_tel.pitch)
        for x, y, _ in P[::3]:
            px, py = to_px(x, y)
            canvas_map.create_rectangle(px - 1, py - 1, px + 1, py + 1, fill="#22C55E", outline="")

    if len(explorer.path) >= 2:
        pts = [c for p in [X[:2]] + explorer.path[explorer.path_idx:] for c in to_px(p[0], p[1])]
        if len(pts) >= 4:
            canvas_map.create_line(*pts, fill="#00E5FF", width=2)
        for p in explorer.path[explorer.path_idx:]:
            px, py = to_px(p[0], p[1])
            canvas_map.create_oval(px - 3, py - 3, px + 3, py + 3, fill="#00E5FF", outline="")
    if explorer.target is not None and explorer.state not in ("IDLE", "DONE"):
        gx, gy = to_px(explorer.target[0], explorer.target[1])
        canvas_map.create_oval(gx - 6, gy - 6, gx + 6, gy + 6, outline="#00E5FF", width=2)
        if explorer.target[2] is not None:
            canvas_map.create_line(gx, gy, gx + 18 * math.cos(explorer.target[2]),
                                   gy - 18 * math.sin(explorer.target[2]), fill="#00E5FF", width=2, arrow=tk.LAST)
    try:
        gx, gy = to_px(float(entry_goal_x.get()), float(entry_goal_y.get()))
        canvas_map.create_line(gx - 6, gy - 6, gx + 6, gy + 6, fill="#00E5FF", width=2)
        canvas_map.create_line(gx - 6, gy + 6, gx + 6, gy - 6, fill="#00E5FF", width=2)
    except ValueError:
        pass

    if explorer.true_pose is not None:
        tx, ty = to_px(explorer.true_pose[0], explorer.true_pose[1])
        canvas_map.create_oval(tx - 5, ty - 5, tx + 5, ty + 5, outline="#FF00FF", width=2)

    rx, ry = to_px(X[0], X[1])
    r = config.ROBOT_RADIUS_M * SCALE
    canvas_map.create_oval(rx - r, ry - r, rx + r, ry + r, outline="#3B82F6", width=2)
    canvas_map.create_line(rx, ry, rx + r * math.cos(X[2]), ry - r * math.sin(X[2]), fill="#3B82F6", width=3)


def show_3d_view():
    """Button 3D VIEW: the occupied voxels in a new window (drag to rotate)."""
    from matplotlib.figure import Figure
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    P = explorer.vm.occupied_centers()
    P = P[P[:, 2] > config.GRID_Z_LO_M] if len(P) else P        # without the floor
    top = tk.Toplevel(root)
    top.title(f"3D map - {len(P)} occupied voxels (floor hidden)")
    fig = Figure(figsize=(7, 6), facecolor="#111111")
    ax = fig.add_subplot(projection="3d")
    ax.set_facecolor("#111111")
    if len(P):
        ax.scatter(P[:, 0], P[:, 1], P[:, 2], c=P[:, 2], cmap="turbo", s=6, marker="s", vmin=0, vmax=config.Z_MAX)
    path = np.array(explorer.odom_path)
    ax.plot(path[:, 0], path[:, 1], 0.02, color="#FEE75C")
    vm = explorer.vm
    ax.set_xlim(vm.lo[0], vm.hi[0])
    ax.set_ylim(vm.lo[1], vm.hi[1])
    ax.set_zlim(0, config.Z_MAX)
    ax.set_box_aspect((vm.hi[0] - vm.lo[0], vm.hi[1] - vm.lo[1], config.Z_MAX))
    for axis, name in ((ax.xaxis, "x (m)"), (ax.yaxis, "y (m)"), (ax.zaxis, "z (m)")):
        axis.label.set_color("white")
        axis.set_label_text(name)
        axis.set_tick_params(colors="white")
    canvas = FigureCanvasTkAgg(fig, master=top)
    canvas.draw()
    canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)


# =====================================================================
# BUTTONS
# =====================================================================
def stop_motors():
    explorer.stop()
    slider_velocity.set(0)
    slider_steering.set(0)
    lbl_nav_status.config(text="State: IDLE (Stop)", fg="#FF5555")


def start_exploration_ui():
    slider_velocity.set(0)
    slider_steering.set(0)
    explorer.start_exploration()


def scan_once_ui():
    slider_velocity.set(0)
    slider_steering.set(0)
    explorer.scan_once()


def go_to_goal_ui():
    try:
        x, y = float(entry_goal_x.get()), float(entry_goal_y.get())
    except ValueError:
        lbl_plan.config(text="Invalid number")
        return
    slider_velocity.set(0)
    slider_steering.set(0)
    explorer.go_to(x, y)


def set_goal_from_click(px, py):
    x, y = (px - ORIGIN_PX[0]) / SCALE, (ORIGIN_PX[1] - py) / SCALE
    for entry, v in ((entry_goal_x, x), (entry_goal_y, y)):
        entry.delete(0, tk.END)
        entry.insert(0, f"{v:.2f}")


SURPRISE_BOX_M = 0.20           # side of the box added by a right click (simulation)
SURPRISE_BOX_HEIGHT_M = 0.40


def add_surprise_box(px, py):
    """Right click (simulation only): a box appears in the room, NOT in the
    map: the robot must see it with the 2D scans while driving."""
    if not var_sim.get():
        return
    x, y = (px - ORIGIN_PX[0]) / SCALE, (ORIGIN_PX[1] - py) / SCALE
    h = SURPRISE_BOX_M / 2
    if math.hypot(x - robot.true_state[0], y - robot.true_state[1]) > config.ROBOT_RADIUS_M + SURPRISE_BOX_M:
        robot.world.boxes.append((x - h, y - h, 0.0, x + h, y + h, SURPRISE_BOX_HEIGHT_M))


def save_metrics_ui():
    row = metrics.summary(explorer)
    file_name = metrics.save_csv(row)
    print("\n=== METRICS ===")
    for key, value in row.items():
        print(f"  {key:22s} {value}")
    print(f"(added to {file_name})\n")
    lbl_plan.config(text=f"Metrics printed in the terminal and added to {file_name}")


# =====================================================================
# CSV RECORDING
# =====================================================================
def toggle_recording():
    global recording_active, recording_start_time, csv_file_handle, csv_writer
    if not recording_active:
        current_dir = os.path.dirname(os.path.abspath(__file__))
        file_name = time.strftime("final_log_%Y%m%d_%H%M%S.csv")
        csv_file_handle = open(os.path.join(current_dir, file_name), 'w', newline='')
        csv_writer = csv.writer(csv_file_handle)
        csv_writer.writerow(["time_s", "robot_time_s", "enc_a", "enc_b", "pitch_deg",
                             "odom_x_m", "odom_y_m", "odom_theta_rad",
                             "true_x_m", "true_y_m", "true_theta_rad",
                             "state", "pwm_a", "pwm_b", "on_a_ms", "on_b_ms",
                             "wheel_meas_l_rad_s", "wheel_meas_r_rad_s", "pitch_cmd_deg", "map",
                             "explored_pct", "path_length_m", "scans", "halts", "replans", "collisions"])
        recording_start_time = time.time()
        recording_active = True
        btn_record.config(text="STOP RECORDING")
        lbl_record_status.config(text=f"Recording: {file_name}", fg="#FF5555")
    else:
        recording_active = False
        csv_file_handle.close()
        btn_record.config(text="START RECORDING")
        lbl_record_status.config(text="Not recording", fg="white")


def record_sample_if_active():
    if not recording_active or not data_updated or last_tel is None:
        return
    true = [f"{v:.4f}" for v in explorer.true_pose] if explorer.true_pose else ["", "", ""]
    csv_writer.writerow([
        f"{time.time() - recording_start_time:.3f}", f"{explorer.t:.1f}", last_tel.enc_a, last_tel.enc_b,
        f"{math.degrees(last_tel.pitch):.2f}", *[f"{v:.4f}" for v in explorer.pose], *true,
        explorer.state, last_cmd[0], last_cmd[1], f"{last_cmd[3] * 1000:.0f}", f"{last_cmd[4] * 1000:.0f}",
        f"{explorer.odom.wheel_speeds[0]:.3f}", f"{explorer.odom.wheel_speeds[1]:.3f}",
        f"{math.degrees(last_cmd[2]):.2f}", active_map,
        metrics_now.get("explored_pct", ""), f"{explorer.odom.path_length:.3f}",
        explorer.n_scans, explorer.n_halts, explorer.n_replans,
        "" if explorer.collisions is None else explorer.collisions])


# =====================================================================
# CONTROL LOOP AND COMMUNICATION
# =====================================================================
def manual_pwm():
    """PWM from the sliders (only when the explorer is IDLE or DONE)."""
    pwm_a, pwm_b = 0, 0
    vel_raw, rot_raw = slider_velocity.get(), slider_steering.get()
    if abs(rot_raw) >= DEAD_ZONE:
        pwm_a, pwm_b = rot_raw, -rot_raw
    elif abs(vel_raw) >= DEAD_ZONE:
        pwm_a, pwm_b = vel_raw, vel_raw
    return int(pwm_a), int(pwm_b)


pulse_after_ids = []


def cancel_pulses():
    while pulse_after_ids:
        root.after_cancel(pulse_after_ids.pop())


def schedule_pulse_ends(pwm_a, pwm_b, pitch, on_a, on_b):
    """Real robot: sends a 0 after on_time for the pulsed wheels (as in the
    labs). The simulator does it by itself."""
    cancel_pulses()
    tick = CONTROL_PERIOD_MS / 1000.0
    state = {"a": pwm_a, "b": pwm_b}

    def stop_wheel(w):
        state[w] = 0
        robot.send(state["a"], state["b"], pitch, var_motor_a.get(), var_motor_b.get())
    for w, pwm, on in (("a", pwm_a, on_a), ("b", pwm_b, on_b)):
        if pwm != 0 and on < tick - 0.005:
            pulse_after_ids.append(root.after(int(on * 1000), stop_wheel, w))


def control_tick():
    """One control tick: explorer -> command -> robot -> telemetry."""
    global last_tel, data_updated
    tick = CONTROL_PERIOD_MS / 1000.0
    pwm_a, pwm_b, pitch, on_a, on_b = explorer.tick(last_tel)
    if explorer.state in ("IDLE", "DONE"):
        pwm_a, pwm_b = manual_pwm()
        on_a = on_b = tick
    last_cmd[:] = [pwm_a, pwm_b, pitch, on_a, on_b]
    tel = robot.step(pwm_a, pwm_b, pitch, var_motor_a.get(), var_motor_b.get(), on_a, on_b)
    if not var_sim.get():
        schedule_pulse_ends(pwm_a, pwm_b, pitch, on_a, on_b)
    data_updated = tel is not None
    if tel is not None:
        last_tel = tel
    elif not var_sim.get():
        last_tel = None if timeout_counter > 5 else last_tel     # robot silent: the explorer waits
    return tel is not None


def update_labels():
    global metrics_now, metrics_version
    X = explorer.pose
    if last_tel is not None:
        lbl_enc.config(text=f"Enc A: {last_tel.enc_a:>7}  | Enc B: {last_tel.enc_b:>7}")
        sweep = f" | sweep {explorer.sweep.progress() * 100:3.0f} %" if explorer.sweep else ""
        lbl_servo.config(text=f"Servo pitch {math.degrees(last_tel.pitch):+6.1f}°{sweep}")
    w = explorer.odom.wheel_speeds
    lbl_pwm.config(text=f"PWM {last_cmd[0]:+4d}/{last_cmd[1]:+4d} ({last_cmd[3] * 1000:3.0f}/{last_cmd[4] * 1000:3.0f} ms)"
                        f" φ̇ {w[0]:+5.1f}/{w[1]:+5.1f}")
    lbl_odom.config(text=f"Odometry x={X[0]:+.3f} y={X[1]:+.3f} θ={math.degrees(X[2]):+6.1f}°")
    if explorer.true_pose is not None:
        T = explorer.true_pose
        lbl_true.config(text=f"True     x={T[0]:+.3f} y={T[1]:+.3f} θ={math.degrees(T[2]):+6.1f}°")
        lbl_sim_err.config(text=f"SIM odometry error {explorer.odometry_error() * 100:4.1f} cm"
                                + (f" | COLLISIONS: {explorer.collisions}" if explorer.collisions else ""))
    else:
        lbl_true.config(text="")
        lbl_sim_err.config(text="")
    color = {"IDLE": "#00FF00", "DONE": "#00FF00", "HALT": "#FF5555"}.get(explorer.state, "#FEE75C")
    lbl_nav_status.config(text=f"State: {explorer.status}"[:58], fg=color)

    if metrics_version != (explorer.map_version, explorer.state):
        metrics_version = (explorer.map_version, explorer.state)
        metrics_now = metrics.summary(explorer)
    m = metrics_now
    err = "-" if m["obstacle_err_mean_m"] is None else (f"mean {m['obstacle_err_mean_m'] * 100:.1f} cm, "
                                                        f"95% {m['obstacle_err_p95_m'] * 100:.1f} cm")
    goal = "-" if m["time_to_goal_s"] is None else f"{m['time_to_goal_s']} s, {m['goal_path_length_m']} m"
    lbl_metrics.config(text=(
        f"Explored {m['explored_pct']:5.1f} %   occupied voxels {m['occupied_voxels']}\n"
        f"Obstacle error {err}\n"
        f"Time {explorer.t:6.1f} s   path {explorer.odom.path_length:5.2f} m   scans {m['scans']}\n"
        f"Halts {m['halts']}   replans {m['replans']}   collisions "
        f"{'-' if m['collisions'] is None else m['collisions']}\n"
        f"Frontier clusters {len(explorer.clusters)}   blacklisted {len(explorer.blacklist.clusters)}\n"
        f"Last goal: {goal}"))


def update_connection(ack_received):
    global timeout_counter
    if var_sim.get():
        canvas_indicator.itemconfig(indicator, fill="#FF00FF")
        lbl_connection.config(text="SIMULATION", fg="#FF00FF")
        return
    if ack_received:
        timeout_counter = 0
        canvas_indicator.itemconfig(indicator, fill="#00FF00")
        lbl_connection.config(text="CONNECTED", fg="#00FF00")
    else:
        timeout_counter += 1
        if timeout_counter > 20:
            canvas_indicator.itemconfig(indicator, fill="#FF0000")
            lbl_connection.config(text="DISCONNECTED", fg="#FF0000")


def reset_steering(event):
    slider_steering.set(0)


def control_loop():
    global loop_after_id
    try:
        ack = False
        n_ticks = int(var_speed.get().replace("x", "")) if var_sim.get() else 1
        for _ in range(n_ticks):
            ack = control_tick() or ack
            record_sample_if_active()
        update_labels()
        draw_map()
        update_connection(ack)
    except Exception as critical_err:
        print(f"\n[!!!] CRITICAL ERROR IN CONTROL LOOP: {critical_err!r} [!!!]")
    loop_after_id = root.after(CONTROL_PERIOD_MS, control_loop)


# =============================================================================
# GRAPHICAL INTERFACE
# =============================================================================
BG = "#2C2F33"
MONO = {"darwin": "Menlo", "win32": "Consolas"}.get(sys.platform, "DejaVu Sans Mono")


class Button(tk.Button):
    """Readable buttons on macOS."""
    def __init__(self, master=None, **kw):
        if sys.platform == "darwin":
            color = kw.pop("bg", None)
            kw["fg"] = "black"
            if color:
                kw["highlightbackground"] = color
        super().__init__(master, **kw)


root = tk.Tk()
root.title("Final project - 3D lidar mapping and exploration")
root.geometry("1100x900")
root.configure(bg=BG)

tele = {"bg": BG, "fg": "#00FF00", "font": (MONO, 10, "bold"), "width": 44, "anchor": "w"}
box = {"bg": BG, "fg": "white", "font": ("Arial", 9, "bold")}
radio = {"bg": BG, "fg": "white", "selectcolor": "#23272A", "activebackground": BG}

frame_main = tk.Frame(root, bg=BG)
frame_main.pack(fill=tk.BOTH, expand=True, pady=10)
frame_left = tk.Frame(frame_main, bg=BG)
frame_left.pack(side=tk.LEFT, fill=tk.Y, padx=10)
frame_right = tk.Frame(frame_main, bg=BG)
frame_right.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True, padx=10)

frame_status = tk.Frame(frame_left, bg=BG)
frame_status.pack(pady=(5, 5))
canvas_indicator = tk.Canvas(frame_status, width=30, height=30, bg=BG, highlightthickness=0)
indicator = canvas_indicator.create_oval(5, 5, 25, 25, fill="#FF0000")
canvas_indicator.pack(side=tk.LEFT)
lbl_connection = tk.Label(frame_status, text="DISCONNECTED", bg=BG, font=("Arial", 12, "bold"),
                          fg="#FF0000", width=14, anchor="w")
lbl_connection.pack(side=tk.LEFT, padx=10)

frame_sim = tk.Frame(frame_left, bg=BG)
frame_sim.pack()
var_sim = tk.IntVar(value=1)
tk.Checkbutton(frame_sim, text="Simulate robot + LIDAR (no hardware)", variable=var_sim, command=on_sim_toggle,
               bg=BG, fg="#FF00FF", selectcolor="#23272A", font=("Arial", 9, "bold")).pack(side=tk.LEFT)
var_speed = tk.StringVar(value="x5")
menu_speed = tk.OptionMenu(frame_sim, var_speed, "x1", "x5", "x20")
menu_speed.config(bg="#23272A", fg="white", highlightthickness=0, width=3)
menu_speed.pack(side=tk.LEFT, padx=4)

lbl_enc = tk.Label(frame_left, text="", **tele); lbl_enc.pack()
lbl_servo = tk.Label(frame_left, text="", **tele); lbl_servo.pack()
lbl_pwm = tk.Label(frame_left, text="", **tele); lbl_pwm.pack()
lbl_odom = tk.Label(frame_left, text="", **{**tele, "fg": "#FEE75C"}); lbl_odom.pack()
lbl_true = tk.Label(frame_left, text="", **{**tele, "fg": "#FF00FF"}); lbl_true.pack()
lbl_sim_err = tk.Label(frame_left, text="", **{**tele, "fg": "#FF00FF"}); lbl_sim_err.pack()
lbl_nav_status = tk.Label(frame_left, text="State: IDLE", bg=BG, fg="#00FF00",
                          font=("Arial", 11, "bold"), width=40)
lbl_nav_status.pack(pady=4)

frame_metrics = tk.LabelFrame(frame_left, text="Metrics", padx=4, pady=2, **box)
frame_metrics.pack(pady=3, fill=tk.X)
lbl_metrics = tk.Label(frame_metrics, text="", bg=BG, fg="white", font=(MONO, 9), width=50, height=6,
                       anchor="w", justify="left")
lbl_metrics.pack()

Button(frame_left, text="RESET (empty map, robot at start pose)", command=reset_all,
       bg="#E67E22", fg="white", font=("Arial", 9, "bold")).pack(pady=3)
var_show_lidar = tk.IntVar(value=1)
tk.Checkbutton(frame_left, text="Show LIDAR hits (green)", variable=var_show_lidar,
               bg=BG, fg="white", selectcolor="#23272A").pack()
var_show_frontiers = tk.IntVar(value=1)
tk.Checkbutton(frame_left, text="Show frontier clusters and viewpoints (purple)", variable=var_show_frontiers,
               bg=BG, fg="white", selectcolor="#23272A").pack()
var_show_truth = tk.IntVar(value=0)
tk.Checkbutton(frame_left, text="Show the true room (simulation, dashed)", variable=var_show_truth,
               bg=BG, fg="white", selectcolor="#23272A").pack()

frame_moti = tk.Frame(frame_left, bg=BG)
frame_moti.pack()
var_motor_a = tk.IntVar(value=1)
var_motor_b = tk.IntVar(value=1)
tk.Checkbutton(frame_moti, text="Motor A (Left)", variable=var_motor_a, bg=BG, fg="white",
               selectcolor="#23272A").pack(side=tk.LEFT, padx=10)
tk.Checkbutton(frame_moti, text="Motor B (Right)", variable=var_motor_b, bg=BG, fg="white",
               selectcolor="#23272A").pack(side=tk.LEFT, padx=10)

slider_velocity = tk.Scale(frame_left, from_=255, to=-255, orient=tk.VERTICAL, length=100, width=25,
                           bg="#23272A", fg="white", highlightthickness=0, troughcolor="#7289DA")
slider_velocity.pack()
slider_steering = tk.Scale(frame_left, from_=-255, to=255, orient=tk.HORIZONTAL, length=280, width=25,
                           bg="#23272A", fg="white", highlightthickness=0, troughcolor="#99AAB5")
slider_steering.bind("<ButtonRelease-1>", reset_steering)
slider_steering.pack()
Button(frame_left, text="STOP", command=stop_motors, bg="#E74C3C", fg="white",
       font=("Arial", 11, "bold"), width=20).pack(pady=5)

frame_record = tk.LabelFrame(frame_left, text="Data Recording", **box)
frame_record.pack(pady=5, fill=tk.X)
btn_record = Button(frame_record, text="START RECORDING", command=toggle_recording,
                    bg="#43B581", fg="white", font=("Arial", 9, "bold"))
btn_record.pack(pady=4)
lbl_record_status = tk.Label(frame_record, text="Not recording", bg=BG, fg="white", width=40)
lbl_record_status.pack(pady=(0, 4))

tk.Label(frame_right, text="Map built by the robot (top-down, origin = robot start pose)", bg=BG, fg="#99AAB5",
         font=("Arial", 10)).pack()
canvas_map = tk.Canvas(frame_right, width=MAP_W, height=MAP_H, bg="#111111",
                       highlightthickness=2, highlightbackground="#7289DA")
canvas_map.pack(pady=5)
canvas_map.bind("<Button-1>", lambda e: set_goal_from_click(e.x, e.y))
canvas_map.bind("<Button-3>", lambda e: add_surprise_box(e.x, e.y))
tk.Label(frame_right, text="Black = unknown | Dark grey = free | Grey = obstacles | Dark red = grown obstacles (C-space)\n"
                           "Orange = seen by the 2D scans while driving | Dark blue = overhang (the robot fits under)\n"
                           "Blue = robot (odometry) | Yellow = odometry path | Magenta = true pose (simulation) | Green = LIDAR hits\n"
                           "Purple = frontier clusters and candidate viewpoints | Cyan = viewpoint / goal and path | Red X = blacklisted\n"
                           "Click = set goal | Right click = add a surprise box (simulation)",
         bg=BG, fg="#777799", font=("Arial", 8)).pack()

frame_plan = tk.LabelFrame(frame_right, text="Exploration and navigation (goal position in m from the origin, or click on the map)",
                           **box)
frame_plan.pack(pady=6, fill=tk.X)
tk.Label(frame_plan, text="room (map_final.py)", bg=BG, fg="white").grid(row=0, column=0, padx=4)
tk.Label(frame_plan, text="goal x (m)", bg=BG, fg="white").grid(row=0, column=1, padx=4)
tk.Label(frame_plan, text="goal y (m)", bg=BG, fg="white").grid(row=0, column=2, padx=4)
var_map = tk.StringVar(value=active_map)
menu_map = tk.OptionMenu(frame_plan, var_map, *map_final.MAPS.keys(), command=on_map_change)
menu_map.config(bg="#23272A", fg="white", highlightthickness=0, width=14)
menu_map.grid(row=1, column=0, padx=4)
entry_goal_x = tk.Entry(frame_plan, width=8); entry_goal_x.grid(row=1, column=1, padx=4, pady=2)
entry_goal_x.insert(0, "3.5")
entry_goal_y = tk.Entry(frame_plan, width=8); entry_goal_y.grid(row=1, column=2, padx=4, pady=2)
entry_goal_y.insert(0, "0.8")
var_view = tk.StringVar(value="grid")
tk.Radiobutton(frame_plan, text="View: planning grid", variable=var_view, value="grid",
               **radio).grid(row=2, column=0, columnspan=2, sticky="w")
tk.Radiobutton(frame_plan, text="View: height of the 3D map", variable=var_view, value="height",
               **radio).grid(row=3, column=0, columnspan=2, sticky="w")
Button(frame_plan, text="START EXPLORATION", command=start_exploration_ui, bg="#0891B2", fg="white",
       font=("Arial", 10, "bold"), width=18).grid(row=0, column=3, rowspan=2, padx=6)
Button(frame_plan, text="SCAN HERE", command=scan_once_ui, bg="#9B59B6", fg="white",
       font=("Arial", 10, "bold"), width=18).grid(row=2, column=3, rowspan=2, padx=6)
Button(frame_plan, text="GO TO GOAL", command=go_to_goal_ui, bg="#43B581", fg="white",
       font=("Arial", 10, "bold"), width=12).grid(row=0, column=4, rowspan=2, padx=6)
Button(frame_plan, text="3D VIEW", command=show_3d_view, bg="#3B82F6", fg="white",
       font=("Arial", 10, "bold"), width=12).grid(row=2, column=4, rowspan=2, padx=6)
Button(frame_plan, text="STOP", command=stop_motors, bg="#E74C3C", fg="white",
       font=("Arial", 10, "bold")).grid(row=0, column=5, rowspan=2, padx=4)
Button(frame_plan, text="SAVE\nMETRICS", command=save_metrics_ui, bg="#7289DA", fg="white",
       font=("Arial", 8, "bold")).grid(row=2, column=5, rowspan=2, padx=4)
lbl_plan = tk.Label(frame_plan, text="", bg=BG, fg="#00E5FF", font=(MONO, 9), width=86, height=1, anchor="w",
                    justify="left")
lbl_plan.grid(row=4, column=0, columnspan=6, sticky="w", padx=4)


def on_closing():
    if loop_after_id is not None:
        root.after_cancel(loop_after_id)
    cancel_pulses()
    if recording_active and csv_file_handle:
        csv_file_handle.close()
    root.destroy()


make_robot()
root.protocol("WM_DELETE_WINDOW", on_closing)
loop_after_id = root.after(CONTROL_PERIOD_MS, control_loop)
root.mainloop()
