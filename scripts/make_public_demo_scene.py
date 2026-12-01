"""Write the original Ridge Road scene in AlpaSim's local artifact format."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
from uuid import NAMESPACE_URL, uuid5
from zipfile import ZipFile

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from metadrive_ais.render.ridge_road import (
    CAMERA,
    EGO_LANE,
    END_X,
    LANE_WIDTH,
    RECORDING_CAMERA,
    ROAD_LIMIT,
    SCENE_ID,
    START_X,
    centerline,
    road_points,
)

IDENTITY = np.eye(4).tolist()
GROUND_MESH = b"""ply
format ascii 1.0
element vertex 4
property float x
property float y
property float z
element face 2
property list uchar int vertex_indices
end_header
-1200 -1200 0
1200 -1200 0
1200 1200 0
-1200 1200 0
3 0 1 2
3 0 2 3
"""


def reference_drive(speed: float) -> dict:
    times = np.arange(501) * 100_000 + 1_000_000
    x = np.arange(len(times)) * 0.1 * speed
    if x[-1] > END_X - 50:
        # Only the start and the demo budget need to be driven. Preserve a
        # positive-length reference route beyond the last simulated frame.
        keep = x <= END_X - 50
        x, times = x[keep], times[keep]
    position = road_points(x, EGO_LANE)
    _, yaw = centerline(x)
    poses = np.repeat(np.eye(4)[None], len(x), axis=0)
    poses[:, 0, 0] = poses[:, 1, 1] = np.cos(yaw)
    poses[:, 1, 0] = np.sin(yaw)
    poses[:, 0, 1] = -np.sin(yaw)
    poses[:, :3, 3] = position
    return {
        "world_to_nre": {"matrix": IDENTITY},
        "camera_calibrations": {
            "front": {"logical_sensor_name": CAMERA},
            "recording": {"logical_sensor_name": RECORDING_CAMERA},
        },
        "rig_trajectories": [
            {
                "sequence_id": SCENE_ID,
                "T_rig_world_timestamps_us": times.tolist(),
                "T_rig_worlds": poses.tolist(),
                "cameras_frame_timestamps_us": {
                    "front": [[t - 30_000, t] for t in times[1::5].tolist()],
                    "recording": [
                        [t - 30_000, t] for t in range(int(times[1]), int(times[-1]), 50_000)
                    ],
                },
                "rig_bbox": {"centroid": [1.2, 0, 0.75], "dim": [4.6, 1.9, 1.5], "rot": [0, 0, 0]},
            }
        ],
    }


def write_map(archive: ZipFile) -> None:
    x = np.linspace(START_X, END_X, 526)
    rails = {
        lateral: dict(zip("xyz", road_points(x, lateral).T.tolist(), strict=True))
        for lateral in (-ROAD_LIMIT, -LANE_WIDTH, 0, LANE_WIDTH, ROAD_LIMIT)
    }
    tables = {
        "clip": [{"key": {"clip_id": SCENE_ID}}],
        "lane": [
            {
                "key": {"clip_id": SCENE_ID, "map_id": name},
                "lane": {"left_rail": rails[left], "right_rail": rails[right]},
            }
            for name, left, right in (("right", 0, -LANE_WIDTH), ("left", LANE_WIDTH, 0))
        ],
        "association": [
            {
                "key": {"clip_id": SCENE_ID, "kind": kind},
                "association": {"subjects": subject, "objects": [neighbor]},
            }
            for kind, subject, neighbor in (
                ("LEFT_LANE", "right", "left"),
                ("RIGHT_LANE", "left", "right"),
            )
        ],
        "road_boundary": [
            {
                "key": {"clip_id": SCENE_ID, "map_id": name},
                "road_boundary": {"location": rails[offset]},
            }
            for name, offset in (("right-edge", -ROAD_LIMIT), ("left-edge", ROAD_LIMIT))
        ],
        "wait_line": [{"key": {"clip_id": SCENE_ID, "map_id": None}}],
        "traffic_sign": [],
    }
    for name, rows in tables.items():
        target = pa.BufferOutputStream()
        pq.write_table(pa.Table.from_pylist(rows), target)
        archive.writestr(f"map_data/{name}.parquet", target.getvalue().to_pybytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--speed-mps", type=float, default=22.0)
    args = parser.parse_args()
    if not 1 <= args.speed_mps <= 30:
        parser.error("--speed-mps must be between 1 and 30")
    rig = reference_drive(args.speed_mps)
    content = json.dumps(rig).encode()
    digest = hashlib.sha256(content).hexdigest()
    uuid = str(uuid5(NAMESPACE_URL, f"metadrive-ais:{SCENE_ID}:{digest}"))
    times = rig["rig_trajectories"][0]["T_rig_world_timestamps_us"]
    meta = {
        "scene_id": SCENE_ID,
        "version_string": "metadrive-ridge-road-v1",
        "training_date": "",
        "dataset_hash": digest,
        "uuid": uuid,
        "is_resumable": False,
        "sensors": {"camera_ids": [CAMERA, RECORDING_CAMERA]},
        "logger": {},
        "time_range": {"start": times[0] / 1e6, "end": times[-1] / 1e6},
    }
    tracks = {
        SCENE_ID: {
            "tracks_data": {
                "tracks_id": [],
                "tracks_label_class": [],
                "tracks_flags": [],
                "tracks_timestamps_us": [],
                "tracks_poses": [],
            },
            "cuboidtracks_data": {"cuboids_dims": []},
        }
    }
    args.output_dir.mkdir(parents=True, exist_ok=True)
    output = args.output_dir / f"{uuid}.usdz"
    with ZipFile(output, "w") as archive:
        archive.writestr("metadata.yaml", yaml.safe_dump(meta))
        archive.writestr("rig_trajectories.json", content)
        archive.writestr("sequence_tracks.json", json.dumps(tracks))
        for name in ("mesh.ply", "mesh_ground.ply"):
            archive.writestr(name, GROUND_MESH)
        write_map(archive)
    print(output)


if __name__ == "__main__":
    main()
