"""
ROB-UY 3303 - Final project: the rooms
Edit this file to add rooms to MAPS and to choose ACTIVE_MAP.

A room is a rectangle with walls and a flat floor at z = 0. The robot
starts at the pose "start" (normally the origin, heading +x).

        y ^
          +---------------------------+ (x1, y1)
          |                           |
          |      R ->  x              |      R = robot start pose
          |                           |
  (x0, y0)+---------------------------+

A map has:
  "room":    (x0, y0, x1, y1), the inside of the 4 walls (m)
  "height":  height of the walls (m)
  "boxes":   obstacles, each an axis-aligned box (x0, y0, z0, x1, y1, z1)
             in meters. z0 > 0 makes an overhang (a shelf, a table top).
  "start":   robot start pose (x, y, theta)

The robot does NOT know the walls or the boxes: it has to find them. They
are used by the simulator (the fake lidar) and by the metrics (ground
truth). For a REAL room, measure the walls and the obstacles with a tape
from the robot start pose and write them here, to get the mapping error.

The voxel map covers the room plus ROOM_MARGIN_M on each side.
"""
import config

ROOM_MARGIN_M = 0.25        # the walls fall in the middle of a 0.10 m voxel

MAPS = {
    # A medium room, 5 m x 4 m, cut in two by a partition wall with a 1.8 m
    # doorway, with one obstacle of each kind:
    #
    #   3.0 +--------------------------------------------------+
    #       |                 doorway   |                      |
    #       S    [pillar]               |           [crate]    |
    #       S                           |                      |
    #       S                 +---------+                      |
    #       |                 | partition                      |
    #       |    R ->         |                    [low box]   |
    #       |                 |                                |
    #  -1.0 +-----------------+--------------------------------+
    #     -1.0               2.0                              4.0
    #   S = shelf on the left wall, 0.6 m above the floor
    "test_room": {
        "room": (-1.0, -1.0, 4.0, 3.0),
        "height": 2.4,
        "boxes": [
            (2.0, -1.0, 0.0, 2.1, 1.2, 2.4),      # partition wall, doorway from y = 1.2 to 3.0
            (0.6, 1.7, 0.0, 0.9, 2.0, 2.4),       # pillar, floor to ceiling
            (3.0, -0.4, 0.0, 3.4, 0.0, 0.12),     # low box: BELOW the lidar, a 2D scan misses it
            (3.1, 1.9, 0.0, 3.6, 2.5, 0.5),       # crate
            (-1.0, 1.0, 0.6, -0.7, 2.2, 0.7),     # shelf: the robot fits under it
        ],
        "start": (0.0, 0.0, 0.0),
    },
    # The same room with nothing in it.
    "empty_room": {
        "room": (-1.0, -1.0, 4.0, 3.0),
        "height": 2.4,
        "boxes": [],
        "start": (0.0, 0.0, 0.0),
    },
    # TODO: the real arena, measured with a tape from the start pose.
    "real_arena": {
        "room": (-0.5, -0.5, 2.5, 2.5),
        "height": 2.4,
        "boxes": [],
        "start": (0.0, 0.0, 0.0),
    },
}

ACTIVE_MAP = "test_room"


def arena(name):
    """Opposite corners (lo, hi) = ([x, y, z], [x, y, z]) of the voxel map
    of a room: the room plus the margin, from just under the floor to the
    max height of interest."""
    x0, y0, x1, y1 = MAPS[name]["room"]
    m = ROOM_MARGIN_M
    return (x0 - m, y0 - m, config.Z_MIN), (x1 + m, y1 + m, config.Z_MAX)
