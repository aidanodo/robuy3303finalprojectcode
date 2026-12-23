"""
ROB-UY 3303 - Final project: the exploration state machine
Run a full simulated exploration with:   python explorer.py

Stop-and-go: the robot scans in 3D only while stopped, and drives with the
servo level, using the lidar as a 2D scanner for safety. Pose from the
wheel odometry.

    INIT -> SCAN -> UPDATE_MAP -> SELECT_VIEWPOINT -> PLAN -> DRIVE -> SCAN ...
      SELECT_VIEWPOINT: no frontier worth a visit            -> DONE
      PLAN: no path                  -> blacklist the viewpoint, SELECT_VIEWPOINT
      DRIVE: hit in the stop zone    -> HALT, mark the cells, PLAN
      DRIVE: the path is now blocked -> PLAN

Use (the GUI and the headless test do the same):
    explorer = Explorer("test_room")
    explorer.start_exploration()
    every control tick:
        pwm_a, pwm_b, pitch, on_a, on_b = explorer.tick(telemetry)
        telemetry = robot.step(pwm_a, pwm_b, pitch, on_a=on_a, on_b=on_b)

After the exploration, go_to(x, y) plans and drives to a goal on the map.
"""
import math

import numpy as np

import config
import controller
import frontiers
import map_final
import metrics
import motors
import safety
import viewpoints
from grid2d import Grid2D
from odometry import Odometry, wrap_angle
from planner import plan_path, path_length
from sweep import Sweep, sweep_headings
from voxel_map import VoxelMap


class Explorer:
    def __init__(self, map_name=map_final.ACTIVE_MAP, verbose=False):
        self.map_name = map_name
        self.verbose = verbose
        self.reset()

    def reset(self):
        """New empty map, robot at the start pose of the room."""
        start = map_final.MAPS[self.map_name]["start"]
        self.vm = VoxelMap(*map_final.arena(self.map_name))
        self.grid = Grid2D.from_voxel_map(self.vm)
        self.odom = Odometry(start)
        self.pose = list(start)
        self.blacklist = viewpoints.Blacklist()
        self.rng = np.random.default_rng(0)
        self.state = "IDLE"
        self.mode = None                # "explore", "scan" or "goto"
        self.status = "IDLE"            # one line for the GUI
        self.t = 0.0                    # s, time since the reset
        self.tel = None
        self.map_version = 0            # +1 each time the voxel map or the grid changes (GUI redraw)
        # what the robot is doing
        self.target = None              # [x, y, theta or None]
        self.viewpoint = None           # the Viewpoint of the target (exploration)
        self.candidates = []            # all the viewpoints of the last selection (GUI)
        self.clusters = []              # frontier clusters of the last selection (GUI)
        self.path = []                  # [[x, y], ...]
        self.path_idx = 0
        self.sweep = None
        self.scan_headings = []
        self.scan_i = 0
        self.scan_data = []
        self.drive_t0 = 0.0
        self.halts_this_target = 0
        self.wheels = motors.WheelControl()
        # metrics
        self.n_scans = 0
        self.n_halts = 0
        self.n_replans = 0
        self.collisions = None          # simulation only
        self.true_pose = None           # simulation only
        self.time_to_goal = None
        self.goal_path_length = None
        self.goal_t0 = 0.0
        self.goal_len0 = 0.0
        self.explore_time = None        # s, when the exploration reached DONE
        self.odom_path = [tuple(start)]

    # ----------------------------------------------------------------
    # Commands (buttons of the GUI)
    # ----------------------------------------------------------------
    def start_exploration(self):
        self.mode = "explore"
        self._set_state("INIT", "starting")

    def scan_once(self):
        """One stop of sweeps here, into the map, then IDLE."""
        self.mode = "scan"
        self._start_scan(self.pose[2])

    def go_to(self, x, y):
        """Plans and drives to the goal position (x, y) on the current map."""
        self.mode = "goto"
        self.target = [x, y, None]
        self.viewpoint = None
        self.halts_this_target = 0
        self.time_to_goal = self.goal_path_length = None
        self.goal_t0, self.goal_len0 = self.t, self.odom.path_length
        self.grid.clear_extra_obstacles()
        self.map_version += 1
        self._set_state("PLAN", f"goal ({x:.2f}, {y:.2f})")

    def stop(self):
        self.mode = None
        self.sweep = None
        self._set_state("IDLE", "stopped")

    # ----------------------------------------------------------------
    # One control tick
    # ----------------------------------------------------------------
    def tick(self, tel):
        """tel = newest Telemetry (None if nothing arrived).
        Returns (pwm_a, pwm_b, pitch command, on_a, on_b): on_a and on_b
        are the times (s) the PWMs stay on during this tick (pulses, see
        motors.py)."""
        self.t += config.DT
        if tel is None:
            self.wheels.reset()
            return 0, 0, 0.0, 0.0, 0.0          # no news from the robot: do not move
        self.tel = tel
        self.pose = self.odom.update(tel.enc_a, tel.enc_b)
        self.collisions, self.true_pose = tel.collisions, tel.true_pose
        if math.hypot(self.pose[0] - self.odom_path[-1][0], self.pose[1] - self.odom_path[-1][1]) > 0.01:
            self.odom_path.append(tuple(self.pose))
        v, w, pitch = getattr(self, "_state_" + self.state.lower())()
        phi_l, phi_r = controller.get_wheel_velocities(v, w)
        # no wheel speed correction in the last centimeters before the goal (as in the labs)
        cruising = not (self.state == "DRIVE" and self.path and math.hypot(
            self.path[-1][0] - self.pose[0], self.path[-1][1] - self.pose[1]) < config.NEAR_GOAL_DIST_M)
        pwm_a, pwm_b, on_a, on_b = self.wheels.command(phi_l, phi_r, self.odom.wheel_speeds, cruising)
        return pwm_a, pwm_b, pitch, on_a, on_b

    def odometry_error(self):
        """Distance (m) between the odometry and the true pose (simulation only)."""
        if self.true_pose is None:
            return None
        return math.hypot(self.pose[0] - self.true_pose[0], self.pose[1] - self.true_pose[1])

    # ----------------------------------------------------------------
    # States: each returns (v, w, pitch)
    # ----------------------------------------------------------------
    def _set_state(self, state, msg=""):
        self.state = state
        self.status = f"{state}" + (f" ({msg})" if msg else "")
        if self.verbose:
            print(f"  [{self.t:7.1f} s] {self.status}")

    def _state_idle(self):
        return 0.0, 0.0, 0.0

    def _state_done(self):
        return 0.0, 0.0, 0.0

    def _state_init(self):
        self.grid.mark_free_disk(self.pose[0], self.pose[1])
        self.map_version += 1
        self._start_scan(self.pose[2])
        return 0.0, 0.0, 0.0

    def _start_scan(self, heading):
        n = sweep_headings()
        self.scan_headings = [wrap_angle(heading + h * math.pi / n) for h in range(n)]
        self.scan_i = 0
        self.scan_data = []
        self.sweep = None
        self._set_state("SCAN", f"sweep 1/{n}")

    def _state_scan(self):
        if self.sweep is None:                  # turn to the heading of this sweep
            v, w, done = controller.turn_controller(self.scan_headings[self.scan_i], self.pose)
            if not done:
                return v, w, 0.0
            self.sweep = Sweep()
        pitch, done = self.sweep.step(self.tel, self.pose)
        if done:
            self.scan_data.append(self.sweep.result())
            self.sweep = None
            self.scan_i += 1
            if self.scan_i >= len(self.scan_headings):
                self._set_state("UPDATE_MAP")
            else:
                self._set_state("SCAN", f"sweep {self.scan_i + 1}/{len(self.scan_headings)}")
            return 0.0, 0.0, 0.0
        return 0.0, 0.0, pitch

    def _state_update_map(self):
        origins = np.vstack([d[0] for d in self.scan_data])
        points = np.vstack([d[1] for d in self.scan_data])
        self.vm.insert_sweep(origins, points)
        self.grid.mark_free_disk(self.pose[0], self.pose[1], rebuild=False)
        self.grid.extra_obstacle[:] = False     # the new sweep saw what the 2D scans saw
        self.grid.update_from_voxels(self.vm)
        self.scan_data = []
        self.n_scans += 1
        self.map_version += 1
        if self.mode == "explore":
            self._set_state("SELECT_VIEWPOINT", f"{len(points)} points added")
        else:
            self.mode = None
            self._set_state("IDLE", f"scan done, {len(points)} points added")
        return 0.0, 0.0, 0.0

    def _state_select_viewpoint(self):
        self.clusters = frontiers.find_frontiers(self.vm)
        while True:
            best, self.candidates = viewpoints.select_viewpoint(
                self.vm, self.grid, self.pose, self.clusters, self.blacklist, self.rng)
            if best is None:
                self.mode = None
                self.target = self.viewpoint = None
                self.path = []
                self.explore_time = self.t
                self._set_state("DONE", "no frontier worth a visit")
                return 0.0, 0.0, 0.0
            if self.blacklist.count_visit(best.cluster.centroid) > config.MAX_VISITS:
                self.blacklist.add_cluster(best.cluster.centroid)   # seen it enough: it will not go away
                continue
            break
        self.viewpoint = best
        self.target = [best.x, best.y, best.theta]
        self.halts_this_target = 0
        self._set_state("PLAN", f"viewpoint ({best.x:.2f}, {best.y:.2f}), gain {best.gain}")
        return 0.0, 0.0, 0.0

    def _state_plan(self):
        self.path = plan_path(self.grid, self.pose, self.target) or []
        if not self.path:
            self._give_up_target("no path")
            return 0.0, 0.0, 0.0
        self.path_idx = 1
        self.drive_t0 = self.t
        self._set_state("DRIVE", f"{path_length(self.path):.2f} m, {len(self.path) - 1} waypoints")
        return 0.0, 0.0, 0.0

    def _give_up_target(self, why):
        """The target cannot be reached: blacklist it and pick another one
        (exploration), or stop (go to goal)."""
        self.path = []
        if self.mode == "explore":
            self.blacklist.add_viewpoint(self.target[0], self.target[1])
            self._set_state("SELECT_VIEWPOINT", f"{why}: viewpoint blacklisted")
        else:
            self.mode = None
            self._set_state("IDLE", f"{why}: goal not reached")

    def _state_drive(self):
        # safety layer: the 2D scan goes into the grid
        robot_xy, world_xy = safety.level_scan_points(self.tel, self.pose)
        self.grid.mark_free_disk(self.pose[0], self.pose[1], rebuild=False)
        changed = self.grid.add_obstacle_points(world_xy)
        if changed:
            self.map_version += 1
        v, w, self.path_idx, done = controller.path_tracking_controller(self.path, self.path_idx, self.pose)
        if done:
            self.path = []
            if self.mode == "explore":
                self._start_scan(self.target[2])
            else:
                self.time_to_goal = self.t - self.goal_t0
                self.goal_path_length = self.odom.path_length - self.goal_len0
                self.mode = None
                self._set_state("IDLE", f"goal reached in {self.time_to_goal:.1f} s")
            return 0.0, 0.0, 0.0
        if v > 0 and safety.in_stop_zone(robot_xy):
            self.n_halts += 1
            self.halts_this_target += 1
            self._set_state("HALT", "obstacle in the stop zone")
            return 0.0, 0.0, 0.0
        if changed and safety.path_blocked(self.grid, self.pose, self.path, self.path_idx):
            self.n_replans += 1
            self._set_state("PLAN", "path blocked, replanning")
            return 0.0, 0.0, 0.0
        if self.t - self.drive_t0 > config.DRIVE_TIMEOUT_S:
            self._give_up_target("drive timeout")
            return 0.0, 0.0, 0.0
        return v, w, 0.0

    def _state_halt(self):
        # the cells of the obstacle are already in the grid (safety layer)
        if self.halts_this_target > config.MAX_HALTS_PER_TARGET:
            self._give_up_target("halted too often")
        else:
            self._set_state("PLAN", "replanning after a halt")
        return 0.0, 0.0, 0.0


# =====================================================================
# HEADLESS SIMULATION
# =====================================================================
def run_until(explorer, robot, states, max_time_s):
    """Runs the control loop on the simulated robot until the explorer is
    in one of the states, or for max_time_s. Returns True if it got there."""
    tel = robot.step(0, 0, 0.0)
    t_end = explorer.t + max_time_s
    while explorer.t < t_end:
        pwm_a, pwm_b, pitch, on_a, on_b = explorer.tick(tel)
        tel = robot.step(pwm_a, pwm_b, pitch, on_a=on_a, on_b=on_b)
        if explorer.state in states:
            return True
    return False


def run_exploration(map_name=map_final.ACTIVE_MAP, max_time_s=3600.0, verbose=True, seed=0):
    """A full exploration in simulation. Returns (explorer, robot)."""
    from sim import SimRobot
    robot = SimRobot(map_name, seed=seed)
    explorer = Explorer(map_name, verbose=verbose)
    explorer.start_exploration()
    run_until(explorer, robot, ("DONE",), max_time_s)
    return explorer, robot


def plot_result(explorer, robot=None):
    """Top view of the map: unknown (dark), free (white), blocked for the
    robot (light red), height of the occupied voxels (colors), the odometry
    path (blue) and the true path end (magenta)."""
    import matplotlib.pyplot as plt
    vm, grid = explorer.vm, explorer.grid
    extent = [vm.lo[0], vm.hi[0], vm.lo[1], vm.hi[1]]
    occ = vm.hits[:, :, 1:] >= config.OCC_HITS
    height = np.where(occ.any(axis=2), (occ * (np.arange(1, vm.shape[2]) + 0.5)).max(axis=2) * vm.voxel + vm.lo[2], np.nan)
    base = np.where(grid.known_free | grid.forced_free, 1.0, 0.25)
    base = np.where(grid.blocked & (base == 1.0), 0.8, base)
    plt.figure(figsize=(8, 6.5))
    plt.imshow(base.T, origin="lower", extent=extent, cmap="gray", vmin=0, vmax=1)
    plt.imshow(height.T, origin="lower", extent=extent, cmap="viridis", vmin=0, vmax=config.Z_MAX)
    plt.colorbar(label="height of the highest occupied voxel (m)")
    p = np.array(explorer.odom_path)
    plt.plot(p[:, 0], p[:, 1], "b-", lw=1, label="odometry path")
    if robot is not None:
        plt.plot(*robot.true_state[:2], "mo", label="true pose")
        for x0, y0, _, x1, y1, _ in robot.world.boxes:
            plt.plot([x0, x1, x1, x0, x0], [y0, y0, y1, y1, y0], "r-", lw=0.8)
    plt.xlabel("x (m)")
    plt.ylabel("y (m)")
    plt.legend(loc="upper right")
    plt.title(f"{explorer.map_name}: {explorer.status}")
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    print("=== exploration of the simulated room ===")
    explorer, robot = run_exploration()
    print("\n=== metrics ===")
    for key, value in metrics.summary(explorer).items():
        print(f"  {key:22s} {value}")
    print("\n=== go to a goal on the explored map: (3.5, 0.8) ===")
    explorer.go_to(3.5, 0.8)
    run_until(explorer, robot, ("IDLE",), 300.0)
    s = metrics.summary(explorer)
    print(f"  time to goal {s['time_to_goal_s']} s, path length {s['goal_path_length_m']} m, "
          f"collisions {s['collisions']}, true distance to the goal "
          f"{math.hypot(robot.true_state[0] - 3.5, robot.true_state[1] - 0.8):.2f} m")
    plot_result(explorer, robot)
