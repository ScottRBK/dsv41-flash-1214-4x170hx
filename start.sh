#!/usr/bin/env bash
# Start DeepSeek-V4.1-Flash-1214 (4x CMP 170HX optimized sm_80 stack).
#
# Usage:
#   ./start.sh                    # start using WEIGHT_MODE from .env (default: fitq)
#   WEIGHT_MODE=exl3 ./start.sh   # start using EXL3 2.90 bpw weights with all engine optimizations
#   HOST=0.0.0.0 ./start.sh       # bind on all interfaces (trusted LAN only)
#   DRY=1 ./start.sh              # print effective server env & argv without starting
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/load_env.sh
source "$SCRIPT_DIR/scripts/load_env.sh"
load_recipe_env "$SCRIPT_DIR"

IMAGE="${IMAGE:-dsv41-flash-1214-4x170hx:latest}"
CONTAINER_NAME="${CONTAINER_NAME:-dsv41-flash}"
WEIGHT_MODE="${WEIGHT_MODE:-fitq}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-8000}"
SERVED_MODEL_NAME="${SERVED_MODEL_NAME:-dsv41-flash}"
MODELS_DIR="${MODELS_DIR:-$SCRIPT_DIR/models}"
CACHE_DIR="${CACHE_DIR:-$SCRIPT_DIR/cache}"
MAX_BATCHED="${MAX_BATCHED:-2048}"
MAX_SEQS="${MAX_SEQS:-8}"
VLLM_SM80_MAX_MODEL_LEN="${VLLM_SM80_MAX_MODEL_LEN:-262144}"
P2P="${P2P:-auto}"
BOOT_CHECK="${BOOT_CHECK:-0}"
READY_TIMEOUT="${READY_TIMEOUT:-1800}"
DRY="${DRY:-0}"

case "$WEIGHT_MODE" in
  fitq|exl3) ;;
  *) echo "start.sh: WEIGHT_MODE must be 'fitq' or 'exl3' (got '$WEIGHT_MODE')" >&2; exit 2 ;;
esac

docker image inspect "$IMAGE" >/dev/null 2>&1 \
  || { echo "start.sh: image '$IMAGE' not found — run ./build.sh first." >&2; exit 1; }

# Resolve relative paths against the repository root (not caller's $PWD)
[[ "$MODELS_DIR" = /* ]] || MODELS_DIR="$SCRIPT_DIR/$MODELS_DIR"
[[ "$CACHE_DIR" = /* ]]  || CACHE_DIR="$SCRIPT_DIR/$CACHE_DIR"
mkdir -p "$CACHE_DIR"
MODELS_DIR="$(realpath "$MODELS_DIR")"
CACHE_DIR="$(realpath "$CACHE_DIR")"

OFFICIAL_DIR="$MODELS_DIR/DeepSeek-V4.1-Flash-1214"
EXPORT_DIR="$MODELS_DIR/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
FITQ_DIR="$MODELS_DIR/fitq-3.0bpw-experts"

if [ "$WEIGHT_MODE" = "fitq" ]; then
  HYBRID_DIR="$MODELS_DIR/DeepSeek-V4.1-Flash-1214-hybrid-fitq-3.0bpw-fp8"
  [ -d "$FITQ_DIR" ] || { echo "start.sh: missing $FITQ_DIR — run ./download.sh first." >&2; exit 1; }
else
  HYBRID_DIR="$MODELS_DIR/DeepSeek-V4.1-Flash-1214-hybrid-exl3-fp8"
fi

for d in "$OFFICIAL_DIR" "$EXPORT_DIR" "$HYBRID_DIR"; do
  [ -d "$d" ] || { echo "start.sh: missing $d — run ./download.sh or set MODELS_DIR." >&2; exit 1; }
done

# Stop existing container owned by this recipe
if docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  "$SCRIPT_DIR/stop.sh"
fi

# Pass API_KEY by name only so the secret never appears in `ps` argv
EXTRA_DOCKER_ARGS=()
if [ -n "${API_KEY:-}" ]; then
  export API_KEY
  EXTRA_DOCKER_ARGS+=(-e API_KEY)
fi
if [ -n "${EXTRA_ARGS:-}" ]; then
  EXTRA_DOCKER_ARGS+=(-e "EXTRA_ARGS=$EXTRA_ARGS")
fi
if [ -n "${CUDA_VISIBLE_DEVICES+x}" ]; then
  EXTRA_DOCKER_ARGS+=(-e "CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES")
fi
if [ "$WEIGHT_MODE" = "fitq" ]; then
  EXTRA_DOCKER_ARGS+=(-v "$FITQ_DIR:/models/fitq-3.0bpw-experts:ro")
fi

# Forward any explicit VLLM_* / NCCL_* overrides from caller environment (including
# optional VLLM_ENGRAM_ROW_CACHE_GIB; when unset, engram_placement.sh auto-sizes it)
while IFS='=' read -r k _; do
  case "$k" in
    VLLM_*|NCCL_*) EXTRA_DOCKER_ARGS+=(-e "$k") ;;
  esac
done < <(env)

# Note: container mount paths retain "1017" to stay symlink-compatible with Morrowmake's
# base /opt/recipe/serve.sh layout while host directories use "1214".
COMMON_ARGS=(
  --ipc=private
  --shm-size=16g
  --user "$(id -u):$(id -g)"
  --env-file "$SCRIPT_DIR/config/prod.env"
  -e LAYOUT=tp4
  -e HOST=0.0.0.0
  -e PORT=8000
  -e BOOT_CHECK="$BOOT_CHECK"
  -e READY_TIMEOUT="$READY_TIMEOUT"
  -e PYTHONDONTWRITEBYTECODE=1
  -e RECIPE_CACHE_ROOT=/cache
  -e TMPDIR=/cache/tmp
  -e HOME=/cache
  -e XDG_CACHE_HOME=/cache/.cache
  -e HF_HOME=/cache/huggingface
  -e FLASHINFER_WORKSPACE_BASE=/cache
  -e TORCHINDUCTOR_CACHE_DIR=/cache/torchinductor
  -e TRITON_CACHE_DIR=/cache/.triton/cache
  -e TORCH_EXTENSIONS_DIR=/cache/.cache/torch_extensions
  -e VLLM_CACHE_ROOT=/cache/.cache/vllm
  -e TILELANG_CACHE_DIR=/cache/.tilelang/cache
  -e TILELANG_TMP_DIR=/cache/.tilelang/cache/tmp
  -e CUDA_CACHE_PATH=/cache/.nv/ComputeCache
  -e VLLM_IMAGE_CACHE_SEED=0
  -e P2P="$P2P"
  -e MAX_BATCHED="$MAX_BATCHED"
  -e MAX_SEQS="$MAX_SEQS"
  -e VLLM_SM80_MAX_MODEL_LEN="$VLLM_SM80_MAX_MODEL_LEN"
  -e SERVED_MODEL_NAME="$SERVED_MODEL_NAME"
  -e NCCL_P2P_LEVEL=SYS
  -e VLLM_CUSTOM_ALLREDUCE_PCIE_P2P=1
  -e VLLM_SM80_ALLREDUCE=1
  -e VLLM_SM80_HOSTSHM_WITH_P2P=1
  -v "$HYBRID_DIR:/models/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8:ro"
  -v "$EXPORT_DIR:/models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw:ro"
  -v "$OFFICIAL_DIR:/models/DeepSeek-V4.1-Flash-1017-engram:ro"
  -v "$CACHE_DIR:/cache"
  "${EXTRA_DOCKER_ARGS[@]}"
)

if [ "$DRY" = "1" ]; then
  exec docker run --rm -e DRY=1 "${COMMON_ARGS[@]}" "$IMAGE"
fi

echo "==> Starting $CONTAINER_NAME (WEIGHT_MODE=$WEIGHT_MODE, bind=$HOST:$PORT, MAX_BATCHED=$MAX_BATCHED, ctx=$VLLM_SM80_MAX_MODEL_LEN)..."
T0=$(date +%s)
docker run -d --name "$CONTAINER_NAME" \
  --label recipe.managed_by=dsv41-flash-1214-4x170hx \
  --restart=no \
  --gpus all \
  -p "$HOST:$PORT:8000" \
  "${COMMON_ARGS[@]}" \
  "$IMAGE" >/dev/null

HEALTH_HOST="$HOST"
[ "$HEALTH_HOST" = "0.0.0.0" ] && HEALTH_HOST="127.0.0.1"

STEPS=$(( READY_TIMEOUT / 2 ))
for ((i = 1; i <= STEPS; i++)); do
  if curl -sf "http://$HEALTH_HOST:$PORT/health" >/dev/null 2>&1; then
    T1=$(date +%s)
    echo "==> $CONTAINER_NAME READY in $((T1 - T0))s at http://$HEALTH_HOST:$PORT/v1 (model: $SERVED_MODEL_NAME)"
    docker logs "$CONTAINER_NAME" 2>&1 | grep -E "GPU KV cache size:|SM80 dense_mxfp8_r5 active|cpu_avx2=on|PREP_GRAPH toggled" | tail -n 6 || true
    exit 0
  fi
  if ! docker ps --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
    echo "==> ERROR: container $CONTAINER_NAME exited during startup! Last 60 log lines:" >&2
    docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
    exit 1
  fi
  sleep 2
done

echo "==> TIMEOUT waiting for http://$HEALTH_HOST:$PORT/health after ${READY_TIMEOUT}s" >&2
echo "==> Container '$CONTAINER_NAME' is still running; follow with 'docker logs -f $CONTAINER_NAME' or stop with './stop.sh'." >&2
docker logs --tail 60 "$CONTAINER_NAME" >&2 || true
exit 1
