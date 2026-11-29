"""Render a GitHub animation of the two stock AlpaSim trackers on a synthetic plan."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from alpasim_controller.mpc_controller import ControllerConfig
from alpasim_controller.system import create_system
from alpasim_grpc.v0 import common_pb2 as common
from alpasim_grpc.v0 import controller_pb2 as controller
from alpasim_utils.geometry import pose_from_grpc
from PIL import Image, ImageDraw, ImageFont

COLORS = ("#ffae85", "#74e4c5")
INK = "#edf6f1"
MUTED = "#a7bdb8"
START_US = 1_000_000


def pose(x: float, y: float, yaw: float = 0) -> common.Pose:
    return common.Pose(
        vec=common.Vec3(x=x, y=y),
        quat=common.Quat(w=np.cos(yaw / 2), z=np.sin(yaw / 2)),
    )


def simulate() -> tuple[np.ndarray, list[np.ndarray]]:
    # Set an unmet speed demand with a gently curving, programmatically defined path.
    t = np.arange(7) * 0.5
    x = 16 * t
    y = 0.1 * np.sin(x / 12)
    yaw = np.arctan(0.1 / 12 * np.cos(x / 12))
    initial = common.StateAtTime(
        timestamp_us=START_US,
        pose=pose(0, 0),
        state=common.DynamicState(linear_velocity=common.Vec3(x=28)),
    )
    request = controller.RunControllerAndVehicleModelRequest(
        state=initial,
        planned_trajectory_in_rig=common.Trajectory(
            poses=[
                common.PoseAtTime(timestamp_us=START_US + int(dt * 1e6), pose=pose(a, b, c))
                for dt, a, b, c in zip(t, x, y, yaw, strict=True)
            ]
        ),
        future_time_us=START_US + 500_000,
        pose_reporting_interval_us=100_000,
        coerce_dynamic_state=True,
    )
    paths = []
    with TemporaryDirectory() as directory:
        for tracker in ("nonlinear", "linear"):
            system = create_system(
                str(Path(directory) / f"{tracker}.csv"),
                initial,
                ControllerConfig(mpc_implementation=tracker),
            )
            response = system.run_controller_and_vehicle_model(request)
            points = [np.zeros(3)]
            for state in response.states:
                p = pose_from_grpc(state.pose_local_to_rig)
                points.append(np.array([*p.vec3[:2], p.yaw()]))
            paths.append(np.stack(points))
    return np.column_stack((x, y)), paths


def draw_animation(plan: np.ndarray, paths: list[np.ndarray], out: Path) -> None:
    size = (1040, 520)
    frame = Image.new("RGB", size, "#10191c")
    draw = ImageDraw.Draw(frame)
    fonts = {
        size: ImageFont.truetype(
            "DejaVuSans-Bold.ttf" if size in (21, 31, 36) else "DejaVuSans.ttf", size
        )
        for size in (13, 15, 17, 21, 31, 36)
    }
    draw.text((32, 24), "ALPASIM  /  SYNTHETIC TRACKING TEST", font=fonts[15], fill=MUTED)
    draw.text((32, 54), "Tracking a slower plan at highway speed", font=fonts[31], fill=INK)
    draw.text((32, 104), "28 m/s initial speed  ·  16 m/s plan  ·  first 0.5 s of vehicle motion",
              font=fonts[17], fill=MUTED)
    draw.rounded_rectangle((24, 153, 720, 444), radius=14, fill="#1a272b")
    draw.rounded_rectangle((736, 153, 1016, 444), radius=14, fill="#1a272b")
    draw.text((43, 169), "Top view", font=fonts[21], fill=INK)
    draw.text((754, 169), "Lateral displacement", font=fonts[21], fill=INK)

    def project(points: np.ndarray) -> np.ndarray:
        return points[..., :2] * (46, -46) + (57, 322)

    for lateral in (-1.8, 1.8):
        y = project(np.array([0, lateral]))[1]
        draw.line((42, y, 701, y), fill="#647a77", width=2)
    positions = np.arange(0, 14, 0.75)
    for x in positions:
        ends = np.array([x, x + 0.35])
        projected = project(np.column_stack((ends, np.interp(ends, plan[:, 0], plan[:, 1]))))
        draw.line([tuple(p) for p in projected], fill="#d9dee0", width=2)
    draw.text((43, 412), "Dashed line  /  planned path", font=fonts[15], fill=MUTED)
    draw.text((699, 413), "Forward →", anchor="ra", font=fonts[15], fill=MUTED)

    for index, color, label in zip(
        range(2), COLORS, ("Default nonlinear", "Stock linear"), strict=True
    ):
        y = 224 + index * 100
        draw.ellipse((755, y + 6, 766, y + 17), fill=color)
        draw.text((777, y), label, font=fonts[17], fill=INK)
    draw.rounded_rectangle((32, 479, 1008, 484), radius=3, fill="#38504d")
    draw.text((32, 491), "0.0 s", font=fonts[13], fill=MUTED)
    draw.text((1008, 491), "0.5 s", anchor="ra", font=fonts[13], fill=MUTED)
    draw.text((520, 491), "Simulation time  ·  slowed for playback", anchor="ma",
              font=fonts[13], fill=MUTED)

    frames = []
    durations = []
    tt = np.linspace(0, 0.5, 26)
    samples = np.linspace(0, 0.5, len(paths[0]))
    for index, t in enumerate(tt):
        canvas = frame.copy()
        layer = ImageDraw.Draw(canvas)
        for i, (color, trajectory) in enumerate(zip(COLORS, paths, strict=True)):
            partial = np.array([
                np.interp(tt[: index + 1], samples, values) for values in trajectory.T
            ]).T
            points = project(partial)
            layer.line([tuple(p) for p in points], width=4, fill=color)
            heading = partial[-1, -1]
            shape = np.array([[12, 0], [5, -6], [-10, -6], [-10, 6], [5, 6]])
            c, s = np.cos(heading), np.sin(heading)
            outline = shape @ np.array([[c, -s], [s, c]]) + points[-1]
            layer.polygon([tuple(p) for p in outline], fill=color, outline="#0a1718")
            y = 246 + i * 100
            layer.text((754, y), f"{abs(partial[-1, 1]):.2f} m", font=fonts[36], fill=color)
        layer.rounded_rectangle((32, 479, 32 + 976 * (t / 0.5), 484), radius=3, fill="#c2f3e4")
        frames.append(canvas.quantize(colors=64))
        durations.append(400 if index == 0 else 1700 if index == len(tt) - 1 else 65)
    out.parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(out, save_all=True, append_images=frames[1:], duration=durations, loop=0)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("docs/assets/tracker-handover.gif"))
    args = parser.parse_args()
    plan, paths = simulate()
    for name, path in zip(("nonlinear", "linear"), paths, strict=True):
        print(f"{name}: x={path[-1, 0]:.3f} m, y={path[-1, 1]:+.3f} m")
    draw_animation(plan, paths, args.out)


if __name__ == "__main__":
    main()
