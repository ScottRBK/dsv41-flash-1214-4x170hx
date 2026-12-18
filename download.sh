#!/usr/bin/env bash
# Download DeepSeek-V4.1-Flash-1214 checkpoints and build symlinked hybrid views.
#
# Runs inside the built Docker image so the host needs no Python/HF packages.
# Resumable and idempotent: safe to re-run, and reuses any existing downloads in MODELS_DIR.
#
# Usage:
#   ./download.sh                      # official 1214 + EXL3 drafter + 40L FITQ 3.00 bpw (default)
#   WEIGHT_MODE=exl3 ./download.sh     # official 1214 + LibertAIDAI EXL3 2.90 bpw only (skips 191 GiB FITQ)
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/load_env.sh
source "$SCRIPT_DIR/scripts/load_env.sh"
load_recipe_env "$SCRIPT_DIR"

IMAGE="${IMAGE:-dsv41-flash-1214-4x170hx:latest}"
WEIGHT_MODE="${WEIGHT_MODE:-fitq}"
MODELS_DIR="${MODELS_DIR:-$SCRIPT_DIR/models}"
CACHE_DIR="${CACHE_DIR:-$SCRIPT_DIR/cache}"
FITQ_WORKERS="${FITQ_WORKERS:-16}"

EXPORT_REPO="${EXPORT_REPO:-LibertAIDAI/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw}"
EXPORT_REVISION="${EXPORT_REVISION:-d2b81d1ef1d58f81294ca77975369bac8a915da3}"
OFFICIAL_REPO="${OFFICIAL_REPO:-deepseek-ai/DeepSeek-V4.1-Flash-1214}"
OFFICIAL_REVISION="${OFFICIAL_REVISION:-1589ebaad349c28fa53ee02584ff0b48c1728522}"
FITQ_REVISION="${FITQ_REVISION:-b916952d26e625aa1e4d5b640fd4f80d0937148b}"
FITQ_WEIGHTS_SHA256="${FITQ_WEIGHTS_SHA256:-657632322153731ff2d7e6312c5cbdc55360de749898290822d81ef0b0504df7}"
FITQ_URL="${FITQ_URL:-https://huggingface.co/AdrienBrault/DeepSeek-V4.1-Flash-1214-FITQ-3.0bpw/resolve/${FITQ_REVISION}/model.fitq}"

case "$WEIGHT_MODE" in
  fitq|exl3) ;;
  *) echo "download.sh: WEIGHT_MODE must be 'fitq' or 'exl3' (got '$WEIGHT_MODE')" >&2; exit 2 ;;
esac

docker image inspect "$IMAGE" >/dev/null 2>&1 \
  || { echo "download.sh: image '$IMAGE' not found — run ./build.sh first." >&2; exit 1; }

# Resolve relative paths against the repository root (not caller's $PWD)
[[ "$MODELS_DIR" = /* ]] || MODELS_DIR="$SCRIPT_DIR/$MODELS_DIR"
[[ "$CACHE_DIR" = /* ]]  || CACHE_DIR="$SCRIPT_DIR/$CACHE_DIR"
mkdir -p "$MODELS_DIR" "$CACHE_DIR"
MODELS_DIR="$(realpath "$MODELS_DIR")"
CACHE_DIR="$(realpath "$CACHE_DIR")"

OFFICIAL_HOST="$MODELS_DIR/DeepSeek-V4.1-Flash-1214"
EXPORT_HOST="$MODELS_DIR/DeepSeek-V4.1-Flash-1214-EXL3-2.9bpw"
HYBRID_EXL3_HOST="$MODELS_DIR/DeepSeek-V4.1-Flash-1214-hybrid-exl3-fp8"
FITQ_HOST="$MODELS_DIR/fitq-3.0bpw-experts"
HYBRID_FITQ_HOST="$MODELS_DIR/DeepSeek-V4.1-Flash-1214-hybrid-fitq-3.0bpw-fp8"

mkdir -p "$OFFICIAL_HOST" "$EXPORT_HOST" "$HYBRID_EXL3_HOST"
if [ "$WEIGHT_MODE" = "fitq" ]; then
  mkdir -p "$FITQ_HOST" "$HYBRID_FITQ_HOST"
fi

# Pass HF_TOKEN by name only so the token value never appears in `ps` argv
HF_ENV_ARGS=()
if [ -n "${HF_TOKEN:-}" ]; then
  export HF_TOKEN
  HF_ENV_ARGS+=(-e HF_TOKEN)
fi

# Note: container paths retain the "1017" prefix to stay symlink-compatible with
# Morrowmake's base /opt/recipe/serve.sh layout while host directories use "1214".
echo "==> Preparing DeepSeek-V4.1-Flash-1214 weights (WEIGHT_MODE=$WEIGHT_MODE, MODELS_DIR=$MODELS_DIR)..."
docker run --rm \
  --user "$(id -u):$(id -g)" \
  -e HOME=/cache \
  -e HF_HOME=/cache/huggingface \
  -e HF_XET_HIGH_PERFORMANCE=1 \
  -e WEIGHT_MODE="$WEIGHT_MODE" \
  -e EXPORT_REPO="$EXPORT_REPO" \
  -e EXPORT_REVISION="$EXPORT_REVISION" \
  -e OFFICIAL_REPO="$OFFICIAL_REPO" \
  -e OFFICIAL_REVISION="$OFFICIAL_REVISION" \
  -e FITQ_URL="$FITQ_URL" \
  -e FITQ_WEIGHTS_SHA256="$FITQ_WEIGHTS_SHA256" \
  -e FITQ_WORKERS="$FITQ_WORKERS" \
  "${HF_ENV_ARGS[@]}" \
  -v "$CACHE_DIR:/cache" \
  -v "$OFFICIAL_HOST:/models/DeepSeek-V4.1-Flash-1017-engram" \
  -v "$EXPORT_HOST:/models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw" \
  -v "$HYBRID_EXL3_HOST:/models/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8" \
  -v "$MODELS_DIR:/host-models" \
  -v "$SCRIPT_DIR/scripts:/work-scripts:ro" \
  --entrypoint /bin/bash \
  "$IMAGE" -euo pipefail -c '
    HF=/opt/venv/bin/hf
    PY=/opt/venv/bin/python3

    echo "[1/4] Downloading official DeepSeek-V4.1-Flash-1214 FP8/BF16 + Engram (~476 GiB, resumable)..."
    "$HF" download "$OFFICIAL_REPO" \
      --revision "$OFFICIAL_REVISION" \
      --local-dir /models/DeepSeek-V4.1-Flash-1017-engram \
      --include config.json model.safetensors.index.json "model-*.safetensors"

    echo "[2/4] Downloading LibertAIDAI EXL3 2.9bpw + 4.0bpw DSpark drafter (~197 GiB, resumable)..."
    "$HF" download "$EXPORT_REPO" \
      --revision "$EXPORT_REVISION" \
      --local-dir /models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw \
      --include config.json model.safetensors.index.json quantization_config.json tokenizer.json tokenizer_config.json "model-*.safetensors"

    if [ ! -f /models/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8/hybrid-build.json ]; then
      echo "[3/4] Building base EXL3+FP8 symlinked hybrid view..."
      # Clear any partial output from an interrupted prior run (builder requires empty dir)
      find /models/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8 -mindepth 1 -delete
      "$PY" /work-scripts/build_hybrid_checkpoint_1214.py \
        --export /models/DeepSeek-V4.1-Flash-1017-EXL3-2.9bpw \
        --source /models/DeepSeek-V4.1-Flash-1017-engram \
        --exl3-modules "^(layers|mtp)\.\d+\.ffn\.experts(\.|$)" \
        --drop "\.engram\.embed\." \
        --ignore-export-missing "(\.attn\.compressor\.ape$|^mtp\.2\.markov_head\.markov_w[12]\.weight$)" \
        --method deepseek_v4_fp8 \
        --out /models/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8
    else
      echo "[3/4] Base EXL3+FP8 hybrid view already built."
    fi

    if [ "$WEIGHT_MODE" = "fitq" ]; then
      echo "[4/4] Streaming & SHA-256 verifying 40 FITQ 3.00 bpw routed-expert layers (~191 GiB, resumable)..."
      "$PY" /work-scripts/export_fitq_layers.py \
        --layers 0-39 \
        --url "$FITQ_URL" \
        --expected-weights-sha256 "$FITQ_WEIGHTS_SHA256" \
        --out-dir /host-models/fitq-3.0bpw-experts \
        --workers "$FITQ_WORKERS"

      echo "[4/4] Building FITQ 3.00 bpw symlinked hybrid view..."
      "$PY" /work-scripts/build_fitq_hybrid_view.py \
        --base-hybrid /models/DeepSeek-V4.1-Flash-1017-hybrid-exl3-fp8 \
        --fitq-dir /host-models/fitq-3.0bpw-experts \
        --fitq-layers 0-39 \
        --out-dir /host-models/DeepSeek-V4.1-Flash-1214-hybrid-fitq-3.0bpw-fp8 \
        --container-fitq-prefix /models/fitq-3.0bpw-experts
    else
      echo "[4/4] WEIGHT_MODE=exl3: skipping FITQ 3.00 bpw export."
    fi
  '

echo "==> Weight preparation complete."
