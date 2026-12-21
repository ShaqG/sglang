#!/usr/bin/env bash
# HTTP benchmark for scenario 128k, concurrency 8, 0% cache.
set -euo pipefail
SCRIPT_DIR=$(cd "$(dirname "$0")" && pwd)
cd "$SCRIPT_DIR"
export BENCH_HOST=${BENCH_HOST:-127.0.0.1} PORT=${PORT:-39088}
base=http://${BENCH_HOST}:${PORT}
export MODEL_PATH=${MODEL_PATH:-/home/weight/DeepSeek-V4.1-Flash-1017}
export PYTHONPATH="$SCRIPT_DIR:${PYTHONPATH:-}" BENCH_WARMUP_TIMEOUT=3600
export INPUT_LEN=131072 OUTPUT_LEN=1024 PREFIX_LEN=0 CONCURRENCY=8 REQUEST_COUNT=$((4 * CONCURRENCY))
export BENCH_SUFFIX_SEED=20261209
AIS_VENV=${AIS_VENV:-/home/lph-1208-bench/ais-venv}
AIS_BENCH=${AIS_BENCH:-$AIS_VENV/bin/ais_bench}
AIS_PYTHON=${AIS_PYTHON:-$AIS_VENV/bin/python}
run=${1:-./results-128k-c8}
mkdir -p "$run"
"$AIS_PYTHON" "$SCRIPT_DIR/prepare_case.py" "$base" 131072 1024 0 --prime | tee "$run/operator-warmup.txt"
shape=$("$AIS_PYTHON" "$SCRIPT_DIR/prepare_case.py" "$base" 131072 1024 0)
read -r INPUT_LEN PREFIX_LEN <<< "$shape"
export INPUT_LEN PREFIX_LEN
test "$INPUT_LEN $PREFIX_LEN" = "131072 0"
printf 'input=%s output=%s prefix=%s concurrency=%s requests=%s\n' "$INPUT_LEN" "$OUTPUT_LEN" "$PREFIX_LEN" "$CONCURRENCY" "$REQUEST_COUNT" | tee "$run/workload.txt"
curl -fsS "$base/server_info" > "$run/server-info.json"
curl -fsS "$base/metrics" > "$run/metrics-before.txt"
"$AIS_BENCH" "$SCRIPT_DIR/aisbench_config.py" --mode perf --num-prompts "$REQUEST_COUNT" --num-warmups 0 -w "$run/aisbench" 2>&1 | tee "$run/aisbench.log"
curl -fsS "$base/metrics" > "$run/metrics-after.txt"
"$AIS_PYTHON" - "$run" "$CONCURRENCY" "131072" "1024" <<'PYVAL' | tee "$run/verification.json"
import csv, json, sys
from pathlib import Path
root=Path(sys.argv[1]); concurrency=int(sys.argv[2]); inp=int(sys.argv[3]); outp=int(sys.argv[4])
summary, = (root/"aisbench").glob("*/performances/*/synthetic.json")
rows=[json.loads(x) for x in summary.with_name("synthetic_details.jsonl").read_text().splitlines()]
metrics={k:v["total"] for k,v in json.loads(summary.read_text()).items()}
assert len(rows)==metrics["Success Requests"]==4*concurrency
assert all(r["success"] and r["input_tokens"]==inp and r["output_tokens"]==outp and r["extra_details_data"]["cached_prompt_tokens"]==0 for r in rows), rows[:2]
with summary.with_suffix(".csv").open(encoding="utf-8-sig",newline="") as f:
    latency={r["Performance Parameters"]:float(r["Average"].split()[0]) for r in csv.DictReader(f) if r["Performance Parameters"] in ("TTFT","TPOT")}
result={"success":len(rows),"input":inp,"output":outp,"cached_pct":0,"avg_ttft_ms":latency["TTFT"],"avg_tpot_ms":latency["TPOT"],"output_token_rate":float(str(metrics["Output Token Throughput"]).split()[0]),"passes":latency["TTFT"]<30000 and latency["TPOT"]<50}
print(json.dumps(result))
PYVAL
