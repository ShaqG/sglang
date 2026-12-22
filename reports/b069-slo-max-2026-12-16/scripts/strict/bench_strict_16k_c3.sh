#!/usr/bin/env bash
# Independent HTTP test command for 16K/1K strict per-request SLO (strict-16k-c3).
# Run in a separate terminal after launch_strict_16k_c3.sh is ready.
set -euo pipefail
SCRIPT_DIR=${SCRIPT_DIR:-/run/sjs/bench/night}
PORT=${PORT:-39088}
OUT=${1:-/run/sjs/bench/runs/http-strict-16k-c3/results}
exec python3 "$SCRIPT_DIR/bench_strict_http.py" \
  --base-url "http://127.0.0.1:${PORT}" \
  --case strict-16k-c3 \
  --output-dir "$OUT"
