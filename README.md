# MetaDrive-AIS

Can learned memory make an end-to-end driving model better in closed loop?
We test VaVAM-B in NVIDIA AlpaSim, using its native eight-frame context as
the baseline for approximate information state (AIS) memory and
simulator-reward training.

## What we found

- **Tracking can cause early departures.** At highway speed, a plan that asks
  for a sudden slowdown can make AlpaSim's default tracker steer away from a
  nearly straight path. The stock linear tracker stays closer to the path.
- **Imitation gains haven't carried over to driving.** The learned adapter
  improved open-loop predictions. AIS memory and latent reinforcement
  learning have yet to improve on stock VaVAM-B in closed loop.

![Two AlpaSim trackers follow the same synthetic plan at highway speed. The nonlinear tracker moves 2.56 m sideways in 0.5 seconds. The linear tracker moves 0.02 m.](docs/assets/tracker-handover.gif)

*Controlled AlpaSim test with a synthetic path and identical tracker inputs.
The animation shows simulated vehicle motion over the first half-second.*

AlpaSim can stop scoring before a rollout ends. The reproduction guide
builds a side-by-side MP4 with telemetry and flags later incidents.

![Camera and route feed VaVAM-B, which proposes a trajectory. AlpaSim executes it and renders a new observation. Optional AIS memory conditions VaVAM-B.](docs/assets/driving-loop.svg)

[Run the demo](docs/REPRODUCE.md) · [Research results](reports/summary.md) ·
[Project design](PROJECT_GUIDELINES.md) · [Sources and licenses](docs/SOURCES.md)

Code is Apache-2.0. Checkpoints and scenes use their providers' licenses.
