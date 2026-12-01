#!/usr/bin/env bash
# Run stock VaVAM-B on the original Ridge Road scene through AlpaSim.
# Usage: bash scripts/run_public_demo.sh <fresh-output> <default|linear> <scene-dir>
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:?pass a fresh output directory}")
tracker=${2:?pass default or linear}
scene_dir=$(realpath -e "${3:?pass the output of make_public_demo_scene.py}")
case "$tracker" in default|linear) ;; *) echo "Unknown tracker: $tracker" >&2; exit 2 ;; esac
if [[ -e "$out" ]]; then
    echo "Output already exists: $out" >&2
    exit 2
fi

export ALPASIM_DIR=${ALPASIM_DIR:-$HOME/ext/alpasim}
export DRIVER_GPU=${DRIVER_GPU:-0}
export ALPASIM_DRIVER_PORT=${ALPASIM_DRIVER_PORT:-6850}
export BASEPORT=${BASEPORT:-34000}
export RIDGE_POLICY_SEED=${RIDGE_POLICY_SEED:-2027}
assets="$ALPASIM_DIR/data/drivers/vavam"
export VAVAM_MUP_SHAPES_DIR=${VAVAM_MUP_SHAPES_DIR:-$assets/mup_shapes}
for file in "$VAVAM_MUP_SHAPES_DIR"/{actionexpert_24layers_baseattentiondim256_baseembeddingdim64,gpt2_24layers_basewidth256}.bsh; do
    if [[ ! -r "$file" ]]; then
        echo "Missing VaVAM base shapes: $file" >&2
        exit 2
    fi
done
py="$ALPASIM_DIR/.venv/bin/python"
port=${RIDGE_RENDERER_PORT:-46150}
if (exec 3<>/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
    echo "Renderer port $port is already in use" >&2
    exit 2
fi
mkdir -p "$out/scene-cache"
PYTHONPATH="${RIDGE_GL_PACKAGES:-}${PYTHONPATH:+:$PYTHONPATH}" \
    "$py" scripts/serve_public_demo.py --port "$port" --device-index "${RIDGE_EGL_DEVICE:-0}" \
    > "$out/renderer.log" 2>&1 &
renderer_pid=$!
cleanup() {
    kill "$renderer_pid" 2>/dev/null || true
    wait "$renderer_pid" 2>/dev/null || true
}
trap cleanup EXIT
ready=false
for _ in $(seq 90); do
    if (exec 3<>/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
        ready=true
        break
    fi
    kill -0 "$renderer_pid" 2>/dev/null || break
    sleep 1
done
"$ready" || { cat "$out/renderer.log"; exit 1; }

env -u ALPASIM_ROLLOUT_SEED \
    DRIVER_SOURCE=external_renderer ALPASIM_RENDERER_ADDRS="[localhost:$port]" \
    ALPASIM_DRIVER_ENTRYPOINT="$PWD/scripts/serve_public_demo_driver.py" \
    DRIVER_OVERRIDES="inference.context_length=8 model.checkpoint_path=$assets/VAM_width_1024_pretrained_139k.pt model.tokenizer_path=$assets/VQ_ds16_16384_llamagen_encoder.jit ${DRIVER_OVERRIDES:-}" \
    scripts/run_alpasim.sh "$out" vavam \
    "scenes.local_usdz_dir=$scene_dir" "scenes.scene_cache=$out/scene-cache" \
    'scenes.scene_ids=[clipgt-metadrive-ridge-road]' \
    "controller=$tracker" trafficsim=disabled 'wizard.run_sim_services=[physics,controller,runtime]' \
    runtime.max_rollout_retries=0 runtime.simulation_config.n_rollouts=1 \
    runtime.simulation_config.force_gt_duration_us=4000000 runtime.simulation_config.n_sim_steps=40 \
    'runtime.simulation_config.cameras=[{height:1080,width:1920,logical_id:camera_front_wide_120fov,frame_interval_us:500000,shutter_duration_us:30000},{height:540,width:960,logical_id:ridge_road_recording,frame_interval_us:50000,shutter_duration_us:30000}]' \
    runtime.endpoints.driver.n_concurrent_rollouts=1 runtime.endpoints.renderer.n_concurrent_rollouts=1 \
    eval.video.camera_id_to_render=ridge_road_recording \
    'eval.scorers.min_ade.time_deltas=[0.5,1.0,2.5,3.0]'
