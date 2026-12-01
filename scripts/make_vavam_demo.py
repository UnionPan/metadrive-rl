"""Make a full-drive video or synchronized comparison from VaVAM ASL rollouts."""

from __future__ import annotations

import argparse
import io
from dataclasses import dataclass
from pathlib import Path

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from metadrive_ais.data.asl import iter_entries, poses_xyyaw
from metadrive_ais.evaluation.summarize import raw_safety_events

WIDTH, HEIGHT = 1280, 720
CAMERA_SIZE = (604, 340)
FPS = 20
BACKGROUND = "#101719"
TEXT = "#f0f5f0"
SECONDARY = "#a3b5ae"
COLORS = ("#ffb685", "#83e6cb")
TITLE = "VaVAM-B  /  Tracker comparison"
LABELS = ("Default nonlinear tracker", "Stock linear tracker")


@dataclass
class Clip:
    scene: str
    handover: float
    times: np.ndarray
    frames: list[Image.Image]
    state_times: np.ndarray
    speeds: np.ndarray
    path_errors: np.ndarray
    first_incident: tuple[float, str] | None = None

    def frame_at(self, time: float) -> Image.Image:
        index = np.searchsorted(self.times, time + 1e-8, side="right") - 1
        return self.frames[max(0, index)]

    def incident_at(self, time: float) -> str | None:
        if self.first_incident is None:
            return None
        when, kind = self.first_incident
        return f"{kind} · +{when:.1f} s" if time + 1e-8 >= self.handover + when else None


def distances_to_path(points: np.ndarray, path: np.ndarray) -> np.ndarray:
    segments = np.diff(path, axis=0)
    offsets = points[:, None, :] - path[None, :-1, :]
    lengths_sq = (segments**2).sum(axis=-1)
    along = (offsets * segments).sum(axis=-1)
    fractions = np.divide(along, lengths_sq, out=np.zeros_like(along), where=lengths_sq > 0).clip(
        0, 1
    )
    return np.linalg.norm(offsets - fractions[..., None] * segments, axis=-1).min(axis=1)


def read_clip(
    path: Path,
    show_incidents: bool = False,
    camera: str = "camera_front_wide_120fov",
    size: tuple[int, int] = CAMERA_SIZE,
) -> Clip:
    camera_times, frames, states = [], [], []
    for entry in iter_entries(path):
        kind = entry.WhichOneof("log_entry")
        if kind == "rollout_metadata":
            meta = entry.rollout_metadata
            _, human = poses_xyyaw(meta.ego_rig_recorded_ground_truth_trajectory)
        elif kind == "driver_camera_image":
            frame = entry.driver_camera_image.camera_image
            if frame.logical_id == camera:
                with Image.open(io.BytesIO(frame.image_bytes)) as rgb:
                    frames.append(rgb.convert("RGB").resize(size, Image.Resampling.LANCZOS))
                camera_times.append(frame.frame_end_us)
        elif kind == "controller_return":
            states.extend(entry.controller_return.states)

    start = meta.session_metadata.render_start_timestamp_us
    handover = meta.force_gt_duration / 1e6
    times = (np.array(camera_times, dtype=np.int64) - start) / 1e6
    state_times = (np.array([s.timestamp_us for s in states], dtype=np.int64) - start) / 1e6
    # During forced replay these returns are superseded by the recorded poses.
    executed = state_times > handover
    positions = np.array([[s.pose_local_to_rig.vec.x, s.pose_local_to_rig.vec.y] for s in states])[
        executed
    ]
    speed = np.array([s.dynamic_state.linear_velocity.x for s in states])[executed]
    if len(times) == 0 or not executed.any():
        raise ValueError(f"{path} needs front camera frames and closed-loop controller returns")
    first_incident = None
    if show_incidents:
        events = raw_safety_events(path.parent)
        first_incident = min(
            (
                (events[key], label)
                for key, label in (
                    ("first_offroad_s", "Off-road"),
                    ("first_at_fault_collision_s", "At-fault collision"),
                )
                if events[key] is not None
            ),
            default=None,
        )
    return Clip(
        meta.session_metadata.scene_id,
        handover,
        np.sort(times),
        [frames[index] for index in np.argsort(times)],
        state_times[executed],
        speed,
        distances_to_path(positions, human[:, :2]),
        first_incident,
    )


def phase_label(clip: Clip, time: float, replay: str) -> str:
    if time < clip.handover:
        return f"{replay}   {time:.1f} s"
    return f"VaVAM in control   +{time - clip.handover:.1f} s"


def video_writer(out: Path, quality: int):
    out.parent.mkdir(parents=True, exist_ok=True)
    writer = imageio_ffmpeg.write_frames(
        str(out),
        (WIDTH, HEIGHT),
        fps=FPS,
        codec="libx264",
        quality=quality,
        macro_block_size=1,
        pix_fmt_out="yuv420p",
        output_params=["-movflags", "+faststart"],
    )
    writer.send(None)
    return writer


def render_drive(
    clip: Clip, out: Path, title: str, tracker: str, replay: str, quality: int
) -> None:
    title_font = ImageFont.truetype("DejaVuSans-Bold.ttf", 27)
    detail_font = ImageFont.truetype("DejaVuSans.ttf", 18)
    small_font = ImageFont.truetype("DejaVuSans.ttf", 15)
    writer = video_writer(out, quality)
    end = clip.times[-1]
    try:
        for time in np.append(np.arange(0, end, 1 / FPS), end):
            frame = clip.frame_at(time).copy()
            draw = ImageDraw.Draw(frame)
            draw.rounded_rectangle((26, 24, 444, 102), radius=8, fill=BACKGROUND)
            draw.text((44, 35), title, font=title_font, fill=TEXT)
            draw.text((45, 74), tracker, font=small_font, fill=SECONDARY)
            draw.rounded_rectangle((26, 620, 1254, 693), radius=8, fill=BACKGROUND)
            color = SECONDARY if time < clip.handover else COLORS[1]
            draw.text((44, 633), phase_label(clip, time, replay), font=detail_font, fill=color)
            if time >= clip.state_times[0]:
                speed = np.interp(time, clip.state_times, clip.speeds) * 3.6
                draw.text(
                    (1234, 642), f"{speed:.0f} km/h", anchor="rm", font=detail_font, fill=TEXT
                )
            incident = clip.incident_at(time)
            if incident:
                draw.text((640, 642), incident, anchor="mm", font=detail_font, fill=COLORS[0])
            start_x, end_x, bar_y = 44, 1234, 669
            progress_x = start_x + (end_x - start_x) * time / end
            handover_x = start_x + (end_x - start_x) * clip.handover / end
            draw.line((start_x, bar_y, end_x, bar_y), fill="#405451", width=3)
            draw.line((start_x, bar_y, progress_x, bar_y), fill=color, width=3)
            draw.line((handover_x, bar_y - 6, handover_x, bar_y + 6), fill=TEXT, width=2)
            writer.send(frame.tobytes())
    finally:
        writer.close()


def render(
    clips: tuple[Clip, Clip],
    out: Path,
    title: str = TITLE,
    labels: tuple[str, str] = LABELS,
    replay: str = "Recorded driving",
    path_name: str = "recorded path",
    scene_label: str | None = None,
    quality: int = 8,
) -> None:
    left, right = clips
    if left.scene != right.scene or left.handover != right.handover:
        raise ValueError("The rollouts must share a scene and handover time")
    end = min(left.times[-1], right.times[-1])
    if end <= left.handover:
        raise ValueError("No shared closed-loop camera interval")
    fonts = {
        size: ImageFont.truetype("DejaVuSans-Bold.ttf" if size >= 24 else "DejaVuSans.ttf", size)
        for size in (14, 16, 18, 24, 32)
    }

    base = Image.new("RGB", (WIDTH, HEIGHT), BACKGROUND)
    draw = ImageDraw.Draw(base)
    draw.text((24, 22), title, font=fonts[32], fill=TEXT)
    draw.text(
        (24, 68),
        "ALPASIM SIMULATION   ·   TWO CLOSED-LOOP ROLLOUTS",
        font=fonts[14],
        fill=SECONDARY,
    )
    draw.text((1256, 69), scene_label or left.scene, anchor="ra", font=fonts[14], fill=SECONDARY)
    panels = (24, 652)
    for x, color, label in zip(panels, COLORS, labels, strict=True):
        draw.rounded_rectangle((x, 101, x + 603, 512), radius=8, fill="#1a2427")
        draw.ellipse((x + 14, 119, x + 24, 129), fill=color)
        draw.text((x + 33, 111), label, font=fonts[18], fill=TEXT)

    draw.text((24, 532), f"Distance from {path_name}", font=fonts[24], fill=TEXT)
    draw.text((1256, 547), "Ego path after handover", anchor="ra", font=fonts[14], fill=SECONDARY)
    x0, x1, y0, y1 = 60, 1256, 646, 579
    maximum = max(1, int(np.ceil(max(clip.path_errors.max() for clip in clips))))
    for fraction in (0, 0.5, 1):
        y = int(y0 - fraction * (y0 - y1))
        draw.line((x0, y, x1, y), fill="#354745")
        draw.text((51, y), f"{maximum * fraction:g} m", anchor="rm", font=fonts[14], fill=SECONDARY)
    draw.text((x0, 669), "0 s", font=fonts[14], fill=SECONDARY)
    draw.text(
        (x1, 669), f"{end - left.handover:.1f} s", anchor="ra", font=fonts[14], fill=SECONDARY
    )

    def chart_x(time):
        return x0 + (time - left.handover) * (x1 - x0) / (end - left.handover)

    writer = video_writer(out, quality)
    incident_times = [
        clip.handover + clip.first_incident[0] for clip in clips if clip.first_incident is not None
    ]
    playback_times = np.append(np.arange(0, end, 1 / FPS), end)
    try:
        for time in playback_times:
            frame = base.copy()
            draw = ImageDraw.Draw(frame)
            for x, color, clip in zip(panels, COLORS, clips, strict=True):
                frame.paste(clip.frame_at(time), (x, 140))
                incident = clip.incident_at(time)
                if incident:
                    label_width = int(draw.textlength(incident, font=fonts[14]))
                    draw.rounded_rectangle(
                        (x + 12, 443, x + 32 + label_width, 471), radius=5, fill=BACKGROUND
                    )
                    draw.text((x + 22, 448), incident, font=fonts[14], fill=COLORS[0])
                if time < clip.state_times[0]:
                    continue
                speed = np.interp(time, clip.state_times, clip.speeds)
                error = np.interp(time, clip.state_times, clip.path_errors)
                draw.text((x + 14, 488), f"{speed * 3.6:3.0f} km/h", font=fonts[16], fill=TEXT)
                draw.text(
                    (x + 590, 488),
                    f"{error:.2f} m from {path_name}",
                    anchor="ra",
                    font=fonts[16],
                    fill=color,
                )
                shown = clip.state_times < time
                trace_times = np.append(clip.state_times[shown], time)
                trace_errors = np.append(clip.path_errors[shown], error)
                points = [
                    (chart_x(t), y0 - e * (y0 - y1) / maximum)
                    for t, e in zip(trace_times, trace_errors, strict=True)
                ]
                draw.line(points, fill=color, width=3)
                px, py = points[-1]
                draw.ellipse((px - 3, py - 3, px + 3, py + 3), fill=color)
            phase = phase_label(left, time, replay)
            draw.text((640, 691), phase, anchor="mm", font=fonts[18], fill=TEXT)
            writer.send(frame.tobytes())
        if any(end - 0.5 <= time <= end for time in incident_times):
            final_frame = frame.tobytes()
            for _ in range(FPS):
                writer.send(final_frame)
    finally:
        writer.close()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("left", type=Path, help="rollout.asl shown on the left")
    parser.add_argument("right", type=Path, nargs="?", help="rollout.asl shown on the right")
    parser.add_argument("--title")
    parser.add_argument("--labels", nargs=2, metavar=("LEFT", "RIGHT"), default=LABELS)
    parser.add_argument("--tracker-label", default="VaVAM-B")
    parser.add_argument("--replay-label", default="Recorded driving")
    parser.add_argument("--path-name", default="recorded path")
    parser.add_argument("--scene-label")
    parser.add_argument("--camera", default="camera_front_wide_120fov")
    parser.add_argument("--quality", default=8, type=int, choices=range(11))
    parser.add_argument(
        "--show-incidents",
        action="store_true",
        help="Annotate the first raw off-road or at-fault collision flag",
    )
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.right is None:
        clip = read_clip(args.left, args.show_incidents, args.camera, (WIDTH, HEIGHT))
        render_drive(
            clip,
            args.out,
            args.title or "VaVAM-B",
            args.tracker_label,
            args.replay_label,
            args.quality,
        )
    else:
        clips = (
            read_clip(args.left, args.show_incidents, args.camera),
            read_clip(args.right, args.show_incidents, args.camera),
        )
        render(
            clips,
            args.out,
            args.title or TITLE,
            tuple(args.labels),
            args.replay_label,
            args.path_name,
            args.scene_label,
            args.quality,
        )


if __name__ == "__main__":
    main()
