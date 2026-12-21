#!/usr/bin/env bash
set -euo pipefail
run=/home/sjs/bench/runs/final-128k
rm -rf "$run"
mkdir -p "$run"
echo "============================================================"
echo "SGLang B069 FINAL 128K | host=192.168.45.97 | 8x Ascend 950DT"
echo "FINAL_RUN_START $(date '+%F %T %Z')"
echo "IMAGE swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B069"
echo "MODEL /home/weight/DeepSeek-V4.1-Flash-1017"
echo "============================================================"
exec docker exec sjs-b069 bash -lc 'exec bash /run/sjs/bench/run_final_128k.sh /run/sjs/bench/runs/final-128k/results' 2>&1 | tee "$run/console.log"
rc=${PIPESTATUS[0]}
echo "FINAL_RUN_END $(date '+%F %T %Z') rc=$rc"
echo "RESULT_JSON_BEGIN"
cat "$run/results/results.jsonl"
echo "RESULT_JSON_END"
exit "$rc"
