#!/usr/bin/env bash
set -euo pipefail

cd "$(dirname "$0")"

export PYTHONUNBUFFERED=1
export PYTHONDONTWRITEBYTECODE=1

if [ -f .env ]; then
    set -a
    # shellcheck source=/dev/null
    source .env
    set +a
fi

: "${GATEWAY_HOST:=0.0.0.0}"
: "${GATEWAY_PORT:=8000}"

# Default to production mode (no reload). Enable reload for local development:
#   GATEWAY_RELOAD=1 ./run.sh
RELOAD_ARGS=()
if [ "${GATEWAY_RELOAD:-0}" = "1" ] || [ "${GATEWAY_RELOAD:-false}" = "true" ]; then
    RELOAD_ARGS=(--reload)
fi

exec uvicorn ollama_fusion_gateway.main:app \
    --host "${GATEWAY_HOST}" \
    --port "${GATEWAY_PORT}" \
    "${RELOAD_ARGS[@]}" \
    "$@"
