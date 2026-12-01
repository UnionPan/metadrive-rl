# MetaDrive-AIS

Can learned memory make an end-to-end driving model better in closed loop?
We test VaVAM-B in NVIDIA AlpaSim, using its native eight-frame context as
the baseline for approximate information state (AIS) memory and
simulator-reward training.

## AlpaSim’s NuRec scenes

NVIDIA published camera footage and a top-down view from an AlpaSim rollout
on scene `clipgt-05bb8212`. The included guide runs VaVAM-B locally on the
NuRec scene catalog under NVIDIA’s dataset terms.

[Watch NVIDIA’s NuRec example](https://developer-blogs.nvidia.com/wp-content/uploads/2025/12/clipgt-05bb8212-63e1-40a8-b4fc-3142c0e94646_8ea25128-e5d7-11f0-b4f2-bfc6e1f1d86d_01.mp4) ·
[Run VaVAM-B on NuRec](docs/REPRODUCE.md)

## Watch VaVAM-B drive in AlpaSim

[![Front-camera footage from two AlpaSim rollouts. After VaVAM-B takes control, the default tracker leaves the road while the stock linear tracker follows it.](docs/assets/ridge-road-preview.gif)](https://cdn.jsdelivr.net/gh/UnionPan/metadrive-rl@main/docs/assets/ridge-road-tracker-comparison.mp4)

[Watch the full drive](https://cdn.jsdelivr.net/gh/UnionPan/metadrive-rl@main/docs/assets/ridge-road-full-drive.mp4) ·
[Watch both trackers](https://cdn.jsdelivr.net/gh/UnionPan/metadrive-rl@main/docs/assets/ridge-road-tracker-comparison.mp4) ·
[Reproduce the demo](docs/RIDGE_ROAD.md)

AlpaSim captured these cameras during two 20-second GPU rollouts on Ridge Road,
an original scene without traffic. The first **4 s** replay the reference drive.
Pretrained VaVAM-B controls the remaining **16 s**.

### What happened

- **The tracker changed the outcome.** Both runs started VaVAM control at
  79 km/h with the same first trajectory, which proposed about 49 km/h over
  the next half-second. The default tracker moved 2.95 m from the reference
  route in that half-second and went off-road **2.5 s after handover**. The
  linear tracker was 0.01 m from the route at the same check and stayed
  on-road for the full run.
- **AIS gains remain open-loop.** The learned adapter improved imitation
  metrics. AIS memory and latent reinforcement learning have yet to improve
  on stock VaVAM-B in closed loop.

[Rollout evidence](docs/assets/ridge-road-results.json) ·
[Research results](reports/summary.md) · [Sources and licenses](docs/SOURCES.md)

Code is Apache-2.0. Checkpoints and scenes use their providers' licenses.
