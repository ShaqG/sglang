#!/usr/bin/env bash
set -euo pipefail
# Requires server started with SGLANG_ADMIN_API_KEY and SGLANG_TORCH_PROFILER_DIR.
BASE_URL=${BASE_URL:-http://127.0.0.1:30000}
KEY=${SGLANG_ADMIN_API_KEY:?set SGLANG_ADMIN_API_KEY}
OUT=${1:-/bench/profile_issue_20261225}
mkdir -p "$OUT"
curl -fsS -X POST "$BASE_URL/start_profile"   -H "Authorization: Bearer $KEY" -H 'Content-Type: application/json'   -d "{"output_dir":"$OUT","start_step":1,"num_steps":8,"activities":["CPU","GPU"]}" >/dev/null
echo "profiling started; workload must run next"
