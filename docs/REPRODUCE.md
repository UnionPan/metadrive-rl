# Run VaVAM-B in AlpaSim

The public [Ridge Road demo](RIDGE_ROAD.md) uses a scene generated from this repository.
This guide runs the separate NuRec experiments.

Use a CUDA-capable Linux host with Docker and NVIDIA Container Toolkit,
`uv`, Rust, Git LFS, and Conda. The commands assume the default AlpaSim checkout
at `~/ext/alpasim`. The host runs the VaVAM driver and gsplat renderer.
Docker runs the simulator, traffic, and vehicle tracker.

## Set up

From this repository:

```bash
scripts/setup_alpasim.sh
git -C "$HOME/ext/alpasim" lfs pull --include "data/trafficsim-models/**"
scripts/setup_render_env.sh
ALPASIM="$HOME/ext/alpasim"
PY="$ALPASIM/.venv/bin/python"
uv pip install --python "$PY" -e . imageio-ffmpeg
"$ALPASIM/data/download_vavam_assets.sh" --model VaVAM-B

SHAPES="$ALPASIM/data/drivers/vavam/mup_shapes"
mkdir -p "$SHAPES"
for name in actionexpert_24layers_baseattentiondim256_baseembeddingdim64 gpt2_24layers_basewidth256; do
  curl -fsSL "https://raw.githubusercontent.com/valeoai/VideoActionModel/v1.0.0/mup_shapes/$name.bsh" \
    -o "$SHAPES/$name.bsh"
done
```

Accept access to the [NuRec scenes](https://huggingface.co/datasets/nvidia/PhysicalAI-Autonomous-Vehicles-NuRec)
and authenticate with Hugging Face. Download the validation scenes to
AlpaSim's cache. The wizard uses CATK weights from the AlpaSim Git LFS checkout.

```bash
"$PY" scripts/download_scenes.py configs/evaluation/splits.yaml "$ALPASIM" val_cl
```

## Run and compare

```bash
SCENE=clipgt-4e05c75c-1fe9-4ff6-b94a-8e297c57a38a
scripts/run_vavam.sh runs/demo/vavam "$SCENE" runtime.simulation_config.n_sim_steps=20
VAVAM_TRACKER=linear scripts/run_vavam.sh runs/demo/vavam-linear "$SCENE" \
  runtime.simulation_config.n_sim_steps=20
"$PY" scripts/make_vavam_demo.py \
  runs/demo/vavam/sim/rollouts/"$SCENE"/*/rollout.asl \
  runs/demo/vavam-linear/sim/rollouts/"$SCENE"/*/rollout.asl \
  --show-incidents --out outputs/demo/tracker-comparison.mp4
```

The launch script uses VaVAM-B's eight frames at 2 Hz and restores the
checkpoint's muP base shapes. This 10-second demo follows the recorded
drive for four seconds before VaVAM takes control. Each run uses independent policy and
CATK sampling. `VAVAM_RATE=4` replans twice as often and keeps the
training frame spacing by sampling every other rendered frame.

Open `outputs/demo/tracker-comparison.mp4` for the synchronized cameras,
speed, distance from the recorded path, and the first incident in each
drive. The raw logs are in `runs/demo/vavam/sim/rollouts/` and the scored
outcomes are in `runs/demo/vavam/sim/aggregate/results-summary.json`.
AlpaSim can end the scored interval once the car leaves the reference
corridor. Check the raw logs for incidents over the full period VaVAM
was in control.

```bash
"$PY" -m metadrive_ais.evaluation.summarize \
  runs/demo/vavam=default runs/demo/vavam-linear=linear --full-horizon-safety
```

For a 20-second replay, omit `runtime.simulation_config.n_sim_steps=20`. Add
`+trafficsim.catk.loader.map_polyline_filter_mode=disabled` to both
launch commands to keep the initial CATK distance crop from discarding
map geometry farther along the drive. CATK still uses its 100 m per-step
filter. Compare runs with the same traffic configuration.

Use a fresh output directory for each run. To pin trials to a GPU use
`DRIVER_GPU`. Concurrent runs need distinct `ALPASIM_RENDERER_PORT`,
`ALPASIM_DRIVER_PORT`, and `BASEPORT` values.

For training, evaluation protocols, and checkpoint export, see the
[experiment log](PROGRESS.md) and [research results](../reports/summary.md).

## Rebuild the synthetic tracker illustration

The animation runs both AlpaSim trackers on a generated path and requires
no scenes or model weights.

```bash
"$PY" scripts/tracker_illustration.py
```
