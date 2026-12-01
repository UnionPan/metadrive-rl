"""Run stock VaVAM with seeded sampling and a recording-only camera."""

import os

import torch
from alpasim_driver import main as driver
from google.protobuf.empty_pb2 import Empty

from metadrive_ais.render.ridge_road import RECORDING_CAMERA


class DemoDriverService(driver.EgoDriverService):
    def submit_image_observation(self, request, context):
        # AlpaSim already saved this camera in the ASL. Keep it out of VaVAM's cache.
        if request.camera_image.logical_id == RECORDING_CAMERA:
            return Empty()
        return super().submit_image_observation(request, context)


if __name__ == "__main__":
    seed = int(os.environ["RIDGE_POLICY_SEED"])
    if not torch.cuda.is_available():
        raise RuntimeError("The public demo requires CUDA for VaVAM-B")
    torch.manual_seed(seed)
    print(f"VaVAM sampling seed {seed}; CUDA device {torch.cuda.get_device_name()}", flush=True)
    driver.EgoDriverService = DemoDriverService
    driver.main()
