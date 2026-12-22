#!/usr/bin/env bash
# Host entry script for 16K/1K strict per-request SLO (strict-16k-c3).
# Run on host 192.168.45.97. Expects sjs-b069 container and /home/sjs mounted at /run/sjs.
set -euo pipefail
run=${1:-/home/sjs/bench/runs/final-strict-16k-c3}
mkdir -p "$run/results"
name=$(basename "$run")
container_results="/run/sjs/bench/runs/$name/results"
echo "============================================================"
echo "SGLang B069 STRICT 16K/1K c3 | host=192.168.45.97 | 8x Ascend 950DT"
echo "STRICT_RUN_START $(date '+%F %T %Z')"
echo "IMAGE swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B069"
echo "MODEL /home/weight/DeepSeek-V4.1-Flash-1017"
echo "============================================================"
docker exec -e PORT="${PORT:-39088}" sjs-b069 bash -lc "exec bash /run/sjs/bench/night/run_strict_16k_c3.sh $container_results" 2>&1 | tee "$run/console.log"
rc=${PIPESTATUS[0]}
echo "STRICT_RUN_END $(date '+%F %T %Z') rc=$rc"
echo "RESULT_JSON_BEGIN"
cat "$run/results/results.jsonl"
echo "RESULT_JSON_END"
exit "$rc"
