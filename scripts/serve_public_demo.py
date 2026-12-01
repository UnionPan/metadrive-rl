"""Serve the original Ridge Road camera over AlpaSim's sensorsim interface."""

from __future__ import annotations

import argparse
import io
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import grpc
import numpy as np
from alpasim_grpc import API_VERSION_MESSAGE
from alpasim_grpc.v0 import common_pb2, sensorsim_pb2_grpc
from alpasim_grpc.v0 import sensorsim_pb2 as sensor
from PIL import Image
from scipy.spatial.transform import Rotation

from metadrive_ais.render.ridge_camera import RidgeCamera
from metadrive_ais.render.ridge_road import (
    CAMERA,
    EGO_LANE,
    RECORDING_CAMERA,
    SCENE_ID,
    centerline,
    road_points,
)

EXTRINSIC = common_pb2.Pose(
    vec=common_pb2.Vec3(x=1.65897811, y=-0.01443456, z=1.51539499),
    quat=common_pb2.Quat(x=-0.49929397, y=0.50399392, z=-0.49729399, w=0.49939397),
)


def camera_spec(logical_id: str = CAMERA) -> sensor.CameraSpec:
    scale = 0.5 if logical_id == RECORDING_CAMERA else 1.0
    return sensor.CameraSpec(
        logical_id=logical_id,
        resolution_w=int(1920 * scale),
        resolution_h=int(1080 * scale),
        shutter_type=sensor.ShutterType.ROLLING_TOP_TO_BOTTOM,
        opencv_pinhole_param=sensor.OpenCVPinholeCameraParam(
            focal_length_x=1545 * scale,
            focal_length_y=1545 * scale,
            principal_point_x=960 * scale,
            principal_point_y=560 * scale,
            radial_coeffs=[-0.356123, 0.172545, -0.05231, 0, 0, 0],
            tangential_coeffs=[-0.00213, 0.000464],
        ),
    )


def matrix(pose) -> np.ndarray:
    q = pose.quat
    result = np.eye(4)
    result[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    result[:3, 3] = [pose.vec.x, pose.vec.y, pose.vec.z]
    return result


class RidgeSensorsim(sensorsim_pb2_grpc.SensorsimServiceServicer):
    def __init__(self, device_index: int) -> None:
        self.device_index = device_index
        self.camera = None

    def _render(self, request) -> sensor.RGBRenderReturn:
        if request.scene_id != SCENE_ID:
            raise ValueError(f"Unknown scene {request.scene_id!r}")
        if request.dynamic_objects:
            raise ValueError("Ridge Road has no simulated traffic")
        if self.camera is None:
            # The server has one worker so the EGL context stays on its creation thread.
            self.camera = RidgeCamera(self.device_index)
            print(self.camera.context.info["GL_RENDERER"], flush=True)
        start = matrix(request.sensor_pose.start_pose)
        end = matrix(request.sensor_pose.end_pose)
        orientation = Rotation.from_matrix(start[:3, :3])
        delta = orientation.inv() * Rotation.from_matrix(end[:3, :3])
        start[:3, :3] = (orientation * Rotation.from_rotvec(delta.as_rotvec() * 0.5)).as_matrix()
        start[:3, 3] = (start[:3, 3] + end[:3, 3]) * 0.5
        spec = sensor.CameraSpec()
        spec.CopyFrom(request.camera_intrinsics)
        if request.resolution_w and request.resolution_w != spec.resolution_w:
            raise ValueError("Ridge Road expected request width to match the camera calibration")
        if request.resolution_h and request.resolution_h != spec.resolution_h:
            raise ValueError("Ridge Road expected request height to match the camera calibration")
        image = Image.fromarray(self.camera.render(start, spec))
        output = io.BytesIO()
        if request.image_format == sensor.ImageFormat.JPEG:
            image.save(output, format="JPEG", quality=int(request.image_quality) or 95)
        elif request.image_format == sensor.ImageFormat.PNG:
            image.save(output, format="PNG")
        else:
            raise ValueError(f"Unsupported image format {request.image_format}")
        return sensor.RGBRenderReturn(image_bytes=output.getvalue())

    def get_version(self, _request, _context):
        return common_pb2.VersionId(
            version_id="metadrive-ridge-road", grpc_api_version=API_VERSION_MESSAGE
        )

    def get_available_scenes(self, _request, _context):
        return common_pb2.AvailableScenesReturn(scene_ids=[SCENE_ID])

    def get_available_cameras(self, _request, _context):
        cameras = [
            sensor.AvailableCamerasReturn.AvailableCamera(
                intrinsics=camera_spec(logical_id),
                rig_to_camera=EXTRINSIC,
                logical_id=logical_id,
            )
            for logical_id in (CAMERA, RECORDING_CAMERA)
        ]
        return sensor.AvailableCamerasReturn(available_cameras=cameras)

    def get_available_ego_masks(self, _request, _context):
        return sensor.AvailableEgoMasksReturn()

    def render_rgb(self, request, context):
        try:
            return self._render(request)
        except ValueError as exc:
            context.abort(grpc.StatusCode.INVALID_ARGUMENT, str(exc))

    def batch_render_rgb(self, request, _context):
        results = []
        for item in request.items:
            result = sensor.BatchRGBRenderReturnItem(camera_name=item.camera_name)
            try:
                result.result.CopyFrom(self._render(item.request))
                result.success = True
            except ValueError as exc:
                result.error_message = str(exc)
            results.append(result)
        return sensor.BatchRGBRenderReturn(items=results)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=46150)
    parser.add_argument("--device-index", type=int, default=0)
    parser.add_argument("--preview", type=Path, help="render one reference camera frame and exit")
    parser.add_argument("--preview-x", type=float, default=60.0)
    args = parser.parse_args()
    if args.preview:
        renderer = RidgeCamera(args.device_index)
        rig = np.eye(4)
        _, yaw = centerline(args.preview_x)
        rig[:3, :3] = Rotation.from_euler("z", yaw).as_matrix()
        rig[:3, 3] = road_points(args.preview_x, EGO_LANE)
        args.preview.parent.mkdir(parents=True, exist_ok=True)
        Image.fromarray(renderer.render(rig @ matrix(EXTRINSIC), camera_spec())).save(args.preview)
        print(renderer.context.info["GL_RENDERER"], args.preview, flush=True)
        return
    server = grpc.server(
        ThreadPoolExecutor(max_workers=1),
        options=[
            ("grpc.max_send_message_length", 64 << 20),
            ("grpc.max_receive_message_length", 64 << 20),
        ],
    )
    sensor_service = RidgeSensorsim(args.device_index)
    sensorsim_pb2_grpc.add_SensorsimServiceServicer_to_server(sensor_service, server)
    server.add_insecure_port(f"127.0.0.1:{args.port}")
    server.start()
    print(f"Ridge Road sensorsim ready on {args.port}", flush=True)
    server.wait_for_termination()


if __name__ == "__main__":
    main()
