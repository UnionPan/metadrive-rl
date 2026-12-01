"""Verify the matched start, complete cameras and outcomes in two Ridge Road rollouts."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
from make_vavam_demo import distances_to_path

from metadrive_ais.data.asl import iter_entries, poses_xyyaw
from metadrive_ais.evaluation.summarize import raw_safety_events
from metadrive_ais.render.ridge_road import CAMERA, RECORDING_CAMERA, SCENE_ID

POLICY_STEP_US = 500_000
RECORDING_STEP_US = 50_000
DURATION_US = 20_000_000
REPLAY_US = 4_000_000


def digest(message) -> str:
    return hashlib.sha256(message.SerializeToString(deterministic=True)).hexdigest()


def verify_run(run: Path) -> dict:
    sim = run / "sim"
    (scored,) = json.loads((sim / "aggregate/results-summary.json").read_text())["rollouts"]
    if scored["clipgt_id"] != SCENE_ID:
        raise ValueError(f"Expected Ridge Road in {run}")
    folder = sim / "rollouts" / SCENE_ID / scored["rollout_id"]
    if not (folder / "_complete").exists():
        raise ValueError(f"Rollout did not complete in {run}")
    path = folder / "rollout.asl"
    cameras = {CAMERA: {}, RECORDING_CAMERA: {}}
    capture_requests = set()
    state, plan, route = None, None, None
    first_step = None
    for entry in iter_entries(path):
        kind = entry.WhichOneof("log_entry")
        if kind == "rollout_metadata":
            meta = entry.rollout_metadata
            start = meta.session_metadata.render_start_timestamp_us
            if meta.force_gt_duration != REPLAY_US:
                raise ValueError(f"Expected a 4 s replay in {path}")
            handover = start + meta.force_gt_duration
            _, reference = poses_xyyaw(meta.ego_rig_recorded_ground_truth_trajectory)
        elif kind == "driver_camera_image":
            frame = entry.driver_camera_image.camera_image
            stream = cameras[frame.logical_id]
            if frame.frame_end_us in stream:
                raise ValueError(f"Duplicate camera frame at {frame.frame_end_us} in {path}")
            stream[frame.frame_end_us] = hashlib.sha256(frame.image_bytes).hexdigest()
        elif kind == "batch_render_request":
            capture_requests.update(
                item.request.frame_end_us
                for item in entry.batch_render_request.items
                if item.camera_name == RECORDING_CAMERA and item.request.HasField("sensor_pose")
            )
        elif kind == "route_request" and entry.route_request.route.timestamp_us == handover:
            route = entry.route_request.route
        elif (
            kind == "controller_request" and entry.controller_request.state.timestamp_us == handover
        ):
            state = entry.controller_request.state
            plan = entry.controller_request.planned_trajectory_in_rig
        elif kind == "controller_return":
            for candidate in entry.controller_return.states:
                if candidate.timestamp_us == handover + POLICY_STEP_US:
                    first_step = candidate
    if state is None or plan is None or route is None or first_step is None:
        raise ValueError(f"Missing learned handover evidence in {path}")

    end = start + DURATION_US
    for camera, step in ((CAMERA, POLICY_STEP_US), (RECORDING_CAMERA, RECORDING_STEP_US)):
        if sorted(cameras[camera]) != list(range(start, end + 1, step)):
            raise ValueError(f"Incomplete camera stream {camera} in {path}")
    if capture_requests != cameras[RECORDING_CAMERA].keys():
        raise ValueError(f"Recording frames differ from native render requests in {path}")
    times, proposed = poses_xyyaw(plan)
    first_plan_x = np.interp(handover + POLICY_STEP_US, times, proposed[:, 0])
    first_pose = first_step.pose_local_to_rig.vec
    first_path_error = distances_to_path(np.array([[first_pose.x, first_pose.y]]), reference[:, :2])
    with path.open("rb") as log:
        asl_hash = hashlib.file_digest(log, "sha256").hexdigest()
    return {
        "scene": SCENE_ID,
        "rollout": scored["rollout_id"],
        "asl_sha256": asl_hash,
        "camera_duration_s": DURATION_US / 1e6,
        "handover_s": REPLAY_US / 1e6,
        "recording_frames": len(cameras[RECORDING_CAMERA]),
        "policy_frames": len(cameras[CAMERA]),
        "camera_context_sha256": [
            cameras[CAMERA][stamp]
            for stamp in range(handover - 7 * POLICY_STEP_US, handover + 1, POLICY_STEP_US)
        ],
        "route_sha256": digest(route),
        "initial_state_sha256": digest(state),
        "initial_plan_sha256": digest(plan),
        "initial_speed_kmh": state.state.linear_velocity.x * 3.6,
        "first_plan_average_forward_speed_kmh": float(first_plan_x / (POLICY_STEP_US / 1e6) * 3.6),
        "first_step_distance_from_reference_m": float(first_path_error[0]),
        "scored_status": scored["status"],
        "scored_duration_s": scored["metrics"]["duration_frac_20s"] * 20,
        **raw_safety_events(folder),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("default", type=Path)
    parser.add_argument("linear", type=Path)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()
    default, linear = verify_run(args.default), verify_run(args.linear)
    keys = ("camera_context_sha256", "route_sha256", "initial_state_sha256", "initial_plan_sha256")
    mismatch = [key for key in keys if default[key] != linear[key]]
    if mismatch:
        raise ValueError(f"Unmatched learned handover: {', '.join(mismatch)}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"default": default, "linear": linear}, indent=2) + "\n")


if __name__ == "__main__":
    main()
