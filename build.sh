#!/usr/bin/env bash
# Build the optimized DeepSeek-V4.1-Flash-1214 sm_80 Docker image from source.
# CPU-only build (no GPUs needed). Override MAX_JOBS / FETCH_DENSE_R5 / IMAGE as needed.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/load_env.sh
source "$SCRIPT_DIR/scripts/load_env.sh"
load_recipe_env "$SCRIPT_DIR"

IMAGE="${IMAGE:-dsv41-flash-1214-4x170hx:latest}"
MAX_JOBS="${MAX_JOBS:-4}"
FETCH_DENSE_R5="${FETCH_DENSE_R5:-1}"

echo "==> Building $IMAGE (MAX_JOBS=$MAX_JOBS, FETCH_DENSE_R5=$FETCH_DENSE_R5)..."
docker build \
  --build-arg "MAX_JOBS=$MAX_JOBS" \
  --build-arg "FETCH_DENSE_R5=$FETCH_DENSE_R5" \
  -t "$IMAGE" \
  "$SCRIPT_DIR"

echo "==> Built $IMAGE successfully."
