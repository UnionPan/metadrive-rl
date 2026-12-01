# Reproduce the Ridge Road VaVAM-B demo

Ridge Road is an original two-lane AlpaSim scene with no simulated traffic.
The repository contains the code for its road, landscape, map, ground mesh,
and reference trajectory. The demo uses no NuRec scenes or imagery. AlpaSim
runs its native physics, tracker and evaluation services. The host runs
pretrained VaVAM-B and the Ridge Road EGL sensorsim on NVIDIA GPUs.

## Set up

Use Linux, a CUDA-capable NVIDIA GPU with EGL, Docker with NVIDIA Container
Toolkit, `uv`, Rust, Git LFS, and DejaVu Sans. The published runs used one
Quadro RTX 8000 for both PyTorch 2.8.0+cu128 and EGL. Run from this repository
in Bash.

```bash
scripts/setup_alpasim.sh
export ALPASIM_DIR="$HOME/ext/alpasim"
docker image inspect alpasim-base:0.134.0 >/dev/null 2>&1 ||
  docker build -t alpasim-base:0.134.0 "$ALPASIM_DIR"
PY="$ALPASIM_DIR/.venv/bin/python"
uv pip install --python "$PY" -e . imageio-ffmpeg==0.6.0
export RIDGE_GL_PACKAGES="$PWD/outputs/ridge-demo-gl"
uv pip install --python "$PY" --target "$RIDGE_GL_PACKAGES" \
  moderngl==5.13.0 glcontext==3.2.0

"$ALPASIM_DIR/data/download_vavam_assets.sh" --model VaVAM-B
SHAPES="$ALPASIM_DIR/data/drivers/vavam/mup_shapes"
mkdir -p "$SHAPES"
for name in actionexpert_24layers_baseattentiondim256_baseembeddingdim64 gpt2_24layers_basewidth256; do
  curl -fsSL "https://raw.githubusercontent.com/valeoai/VideoActionModel/v1.0.0/mup_shapes/$name.bsh" \
    -o "$SHAPES/$name.bsh"
done
```

## Run both trackers and render the videos

```bash
SCENE_DIR=outputs/vavam_public_demo/scene-capture
DEFAULT_RUN=runs/public_demo/ridge-capture-default
LINEAR_RUN=runs/public_demo/ridge-capture-linear
export DRIVER_GPU=0 RIDGE_EGL_DEVICE=0 RIDGE_POLICY_SEED=2027

"$PY" scripts/make_public_demo_scene.py "$SCENE_DIR" --speed-mps 22
bash scripts/run_public_demo.sh "$DEFAULT_RUN" default "$SCENE_DIR"
bash scripts/run_public_demo.sh "$LINEAR_RUN" linear "$SCENE_DIR"

"$PY" scripts/verify_public_demo.py "$DEFAULT_RUN" "$LINEAR_RUN" \
  --out outputs/vavam_public_demo/ridge-road-results.json

DEFAULT_ASL=("$DEFAULT_RUN"/sim/rollouts/*/*/rollout.asl)
LINEAR_ASL=("$LINEAR_RUN"/sim/rollouts/*/*/rollout.asl)
VIDEO_DIR=outputs/vavam_public_demo
"$PY" scripts/make_vavam_demo.py "${LINEAR_ASL[0]}" \
  --camera ridge_road_recording --replay-label 'Reference replay' \
  --title 'Ridge Road · VaVAM-B' --tracker-label 'ALPASIM SIMULATION  ·  Stock linear tracker' \
  --quality 6 --show-incidents --out "$VIDEO_DIR/ridge-road-full-drive.mp4"
"$PY" scripts/make_vavam_demo.py "${DEFAULT_ASL[0]}" "${LINEAR_ASL[0]}" \
  --camera ridge_road_recording --replay-label 'Reference replay' \
  --path-name 'reference route' --scene-label 'RIDGE ROAD' --title 'VaVAM-B  /  Tracker comparison' \
  --quality 6 --show-incidents --out "$VIDEO_DIR/ridge-road-tracker-comparison.mp4"

FFMPEG=$("$PY" -c 'import imageio_ffmpeg; print(imageio_ffmpeg.get_ffmpeg_exe())')
"$FFMPEG" -y -ss 2.8 -i "$VIDEO_DIR/ridge-road-tracker-comparison.mp4" -t 5.5 \
  -filter_complex '[0:v]fps=10,scale=880:-1:flags=lanczos,split[a][b];[a]palettegen=max_colors=112[p];[b][p]paletteuse=dither=bayer:bayer_scale=3' \
  -loop 0 "$VIDEO_DIR/ridge-road-preview.gif"
```

Use a fresh run directory on each attempt. VaVAM observes its stock
front camera at 2 Hz with eight-frame context. A colocated 20 Hz camera
records from the same AlpaSim runtime and is kept out of the policy input.
The host service seeds PyTorch at startup. The verifier checks that the two
ASLs contain byte-identical inputs at handover, including the eight policy
frames, route and vehicle state, and the same first VaVAM plan.

## Results

| Tracker | Distance from reference route at +0.5 s | First off-road flag | At-fault collision | Recorded horizon |
| --- | ---: | ---: | --- | ---: |
| Default nonlinear | 2.95 m | +2.5 s | None recorded | 20 s |
| Stock linear | 0.01 m | None recorded | None recorded | 20 s |

Times with a `+` start at the 4 s handover. The 20 s includes replay.
AlpaSim scored 1.5 s after handover for the default arm before the car
left the reference corridor. The later off-road flag comes from the full
`metrics.parquet` history. Each video's camera frames come from that run's
`rollout.asl`, which has all 401 recording frames with native render requests.
The [verified results](assets/ridge-road-results.json) give both rollout
IDs, source log hashes, and handover checks. This is one matched case on
one road, with a single sampling seed.

Ridge Road's original source and footage are covered by this repository's
[Apache-2.0 license](../LICENSE). VaVAM-B weights are downloaded separately
under Valeo's [research license](https://github.com/valeoai/VideoActionModel/blob/v1.0.0/LICENSE_MODEL).
