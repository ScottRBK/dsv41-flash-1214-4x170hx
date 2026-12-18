#!/usr/bin/env bash
# Stop and remove the DeepSeek-V4.1-Flash-1214 container managed by this recipe.
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=scripts/load_env.sh
source "$SCRIPT_DIR/scripts/load_env.sh"
load_recipe_env "$SCRIPT_DIR"

CONTAINER_NAME="${CONTAINER_NAME:-dsv41-flash}"

if ! docker ps -a --format '{{.Names}}' | grep -qx "$CONTAINER_NAME"; then
  echo "==> $CONTAINER_NAME is not running."
  exit 0
fi

managed=$(docker inspect -f '{{index .Config.Labels "recipe.managed_by"}}' "$CONTAINER_NAME" 2>/dev/null || true)
if [ "$managed" != "dsv41-flash-1214-4x170hx" ]; then
  echo "stop.sh: refusing to stop '$CONTAINER_NAME' (not managed by dsv41-flash-1214-4x170hx; label='$managed')." >&2
  exit 1
fi

echo "==> Stopping $CONTAINER_NAME..."
docker stop -t 30 "$CONTAINER_NAME" >/dev/null 2>&1 || true
docker rm -f "$CONTAINER_NAME" >/dev/null 2>&1 || true
echo "==> Stopped."
