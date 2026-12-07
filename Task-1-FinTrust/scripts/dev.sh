#!/usr/bin/env bash
# Start the FinTrust development stack: backend API + frontend dev server.
#
# Why this exists: the dashboard shows "API unreachable" whenever the FastAPI
# process is not listening on :8000, because the Vite dev server proxies
# /health and /api/* to it. Starting only the frontend is the usual cause.
#
#   ./scripts/dev.sh          # start both, stream logs
#   ./scripts/dev.sh --check  # report status without starting anything
#
# The frontend proxies to http://127.0.0.1:8000 by default; override with
# FINTRUST_API_TARGET=http://host:port ./scripts/dev.sh
set -uo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
API_HOST="${FINTRUST_API_HOST:-0.0.0.0}"
API_PORT="${FINTRUST_API_PORT:-8000}"
WEB_PORT="${FINTRUST_WEB_PORT:-5173}"
PY="${PYTHON:-python3}"

port_open() { (exec 3<>"/dev/tcp/127.0.0.1/$1") 2>/dev/null && exec 3>&-; }

report() {
  echo "FinTrust status"
  for p in "$API_PORT:backend (uvicorn)" "$WEB_PORT:frontend (vite)"; do
    port="${p%%:*}"; name="${p##*:}"
    if port_open "$port"; then
      echo "  [up]   $name on :$port"
    else
      echo "  [down] $name on :$port"
    fi
  done
  if port_open "$API_PORT" && port_open "$WEB_PORT"; then
    code=$(curl -s -o /dev/null -w '%{http_code}' "http://127.0.0.1:$WEB_PORT/health" || true)
    echo "  proxy /health -> HTTP ${code:-000}"
    case "$code" in
      200) echo "  Dashboard will show: API online" ;;
      *)   echo "  Dashboard will show: API UNREACHABLE (proxy cannot reach the backend)" ;;
    esac
  fi
}

if [[ "${1:-}" == "--check" ]]; then
  report
  exit 0
fi

cleanup() {
  echo
  echo "Stopping FinTrust..."
  [[ -n "${API_PID:-}" ]] && kill "$API_PID" 2>/dev/null
  [[ -n "${WEB_PID:-}" ]] && kill "$WEB_PID" 2>/dev/null
  wait 2>/dev/null
  exit 0
}
trap cleanup INT TERM

if port_open "$API_PORT"; then
  echo "backend already listening on :$API_PORT — leaving it alone"
else
  echo "starting backend on :$API_PORT"
  ( cd "$ROOT/backend" && exec "$PY" -m uvicorn app.main:app \
      --host "$API_HOST" --port "$API_PORT" ) &
  API_PID=$!
  # Wait for readiness rather than a fixed sleep, so a slow first import of
  # xgboost/shap does not produce a spurious "API unreachable" flash.
  for _ in $(seq 1 60); do
    port_open "$API_PORT" && break
    sleep 0.5
  done
  port_open "$API_PORT" \
    && echo "backend ready on :$API_PORT" \
    || { echo "backend FAILED to start"; kill "$API_PID" 2>/dev/null; exit 1; }
fi

if port_open "$WEB_PORT"; then
  echo "frontend already listening on :$WEB_PORT — leaving it alone"
else
  if [[ ! -d "$ROOT/frontend/node_modules" ]]; then
    echo "installing frontend dependencies (first run)"
    ( cd "$ROOT/frontend" && npm ci )
  fi
  echo "starting frontend on :$WEB_PORT"
  ( cd "$ROOT/frontend" && exec npm run dev ) &
  WEB_PID=$!
fi

echo
report
echo
echo "Press Ctrl-C to stop."
wait
