"""Original road geometry shared by the public demo's map and camera renderer."""

from __future__ import annotations

import numpy as np

SCENE_ID = "clipgt-metadrive-ridge-road"
CAMERA = "camera_front_wide_120fov"
RECORDING_CAMERA = "ridge_road_recording"
LANE_WIDTH = 3.7
SHOULDER_WIDTH = 1.6
ROAD_LIMIT = LANE_WIDTH + SHOULDER_WIDTH
START_X, END_X = -100.0, 950.0
EGO_LANE = -LANE_WIDTH / 2


def centerline(x):
    """World y and heading for a broad S bend along world x."""
    y = 17.0 * (1 - np.cos(x / 145)) + 2.2 * np.sin(x / 41)
    dy_dx = 17.0 / 145 * np.sin(x / 145) + 2.2 / 41 * np.cos(x / 41)
    return y, np.arctan(dy_dx)


def road_points(x, lateral, z=0.0) -> np.ndarray:
    """World coordinates along the road at a signed offset to the left."""
    y, yaw = centerline(x)
    return np.stack(
        np.broadcast_arrays(x - lateral * np.sin(yaw), y + lateral * np.cos(yaw), z), axis=-1
    )
