#!/usr/bin/env bash
# Corrected eight-frame VaVAM-B with the local gsplat renderer and CATK.
# Usage: scripts/run_vavam.sh <fresh-output-dir> <comma-separated-scene-ids> [wizard overrides]
# Env: VAVAM_RATE=2|4 VAVAM_TRACKER=default|linear DRIVER_GPU=0
#      ALPASIM_DIR=~/ext/alpasim ALPASIM_RENDERER_PORT=46110
#      ALPASIM_DRIVER_PORT=6789 BASEPORT=6000
set -euo pipefail
cd "$(dirname "$0")/.."
out=$(realpath -m "${1:?pass a fresh output directory}")
scenes=${2:?pass comma-separated scene IDs}
shift 2

rate=${VAVAM_RATE:-2}
tracker=${VAVAM_TRACKER:-default}
case "$rate" in 2|4) ;; *) echo "VAVAM_RATE must be 2 or 4" >&2; exit 2 ;; esac
case "$tracker" in default|linear) ;; *) echo "VAVAM_TRACKER must be default or linear" >&2; exit 2 ;; esac
if [[ -e "$out" ]]; then
    echo "Output already exists: $out" >&2
    exit 2
fi

export ALPASIM_DIR=${ALPASIM_DIR:-$HOME/ext/alpasim}
assets="$ALPASIM_DIR/data/drivers/vavam"
export VAVAM_MUP_SHAPES_DIR=${VAVAM_MUP_SHAPES_DIR:-$assets/mup_shapes}
for file in "$VAVAM_MUP_SHAPES_DIR"/{actionexpert_24layers_baseattentiondim256_baseembeddingdim64,gpt2_24layers_basewidth256}.bsh; do
    if [[ ! -r "$file" ]]; then
        echo "Missing VaVAM base shapes: $file" >&2
        exit 2
    fi
done

gpu=${DRIVER_GPU:-0}
port=${ALPASIM_RENDERER_PORT:-46110}
if (exec 3<>/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
    echo "Renderer port $port is already in use" >&2
    exit 2
fi
mkdir -p "$out"
SCENE_GLOB=${SCENE_GLOB:-$ALPASIM_DIR/data/nre-artifacts/all-usdzs/*.usdz} \
    scripts/serve_gsplat_renderer.sh "$port" "$gpu" > "$out/renderer.log" 2>&1 &
renderer_pid=$!
cleanup() {
    kill "$renderer_pid" 2>/dev/null || true
    wait "$renderer_pid" 2>/dev/null || true
}
trap cleanup EXIT
ready=false
for _ in $(seq 120); do
    if (exec 3<>/dev/tcp/127.0.0.1/"$port") 2>/dev/null; then
        ready=true
        break
    fi
    kill -0 "$renderer_pid" || break
    sleep 1
done
"$ready" || { tail -30 "$out/renderer.log"; exit 1; }

interval=$((1000000 / rate))
# VaVAM supplies three seconds of planned poses. A five-second request drops all minADE values.
DRIVER_GPU="$gpu" DRIVER_SOURCE=external_renderer ALPASIM_RENDERER_ADDRS="[localhost:$port]" \
    DRIVER_OVERRIDES="inference.context_length=8 inference.subsample_factor=$((rate / 2)) model.checkpoint_path=$assets/VAM_width_1024_pretrained_139k.pt model.tokenizer_path=$assets/VQ_ds16_16384_llamagen_encoder.jit ${DRIVER_OVERRIDES:-}" \
    scripts/run_alpasim.sh "$out" vavam "scenes.scene_ids=[$scenes]" \
    "controller=$tracker" trafficsim=catk \
    runtime.max_rollout_retries=0 \
    runtime.simulation_config.n_rollouts=1 \
    runtime.simulation_config.force_gt_duration_us=4000000 \
    "runtime.simulation_config.control_timestep_us=$interval" \
    "runtime.simulation_config.cameras.0.frame_interval_us=$interval" \
    "runtime.simulation_config.n_sim_steps=$((20 * rate))" \
    runtime.endpoints.driver.n_concurrent_rollouts=1 \
    runtime.endpoints.renderer.n_concurrent_rollouts=1 \
    'eval.scorers.min_ade.time_deltas=[0.5,1.0,2.5,3.0]' \
    eval.allow_aggregation_with_failed_rollouts=True "$@"
