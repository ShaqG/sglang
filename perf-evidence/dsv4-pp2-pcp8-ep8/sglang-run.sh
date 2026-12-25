#!/usr/bin/env bash
set -eo pipefail
rank=$1
port=${2:-29501}
model=/mnt/weight/HF-DeepSeek-V4-Flash/DeepSeek-V4-Flash-BF16-W8A8-MXFP8
source /usr/local/Ascend/ascend-toolkit/set_env.sh
source /usr/local/Ascend/cann/share/info/ascendnpu-ir/bin/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh --cxx_abi=1
export PYTHONPATH=/sgl-workspace/sglang/python:${PYTHONPATH:-}
export SGLANG_USE_MODELSCOPE=0
export HF_HUB_OFFLINE=1
export ASCEND_RT_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True
export HCCL_SOCKET_IFNAME=enp35s0f2
export GLOO_SOCKET_IFNAME=enp39s0f0
export HCCL_OP_EXPANSION_MODE=AIV
export SGLANG_SET_CPU_AFFINITY=1
export OMP_PROC_BIND=false
export OMP_NUM_THREADS=8
export SGLANG_OPT_FLASHMLA_SPARSE_PREFILL="${SGLANG_OPT_FLASHMLA_SPARSE_PREFILL:-0}"
export SGLANG_OPT_FP8_WO_A_GEMM=0
export SGLANG_OPT_FUSE_WQA_WKV=0
export SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK="${SGLANG_OPT_USE_FUSED_HASH_TOPK:-False}"
export SGLANG_OPT_USE_TILELANG_MHC_PRE=False
export SGLANG_OPT_USE_TILELANG_MHC_POST=False
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=False
export SGLANG_DSV4_FP4_EXPERTS=False
export INF_NAN_MODE_FORCE_DISABLE=1
export STREAMS_PER_DEVICE=32
export SGLANG_NPU_USE_MULTI_STREAM="${SGLANG_NPU_USE_MULTI_STREAM:-1}"
export SGLANG_OPT_USE_OVERLAP_STORE_CACHE=False
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM="${SGLANG_ENABLE_OVERLAP_PLAN_STREAM:-1}"
export SGLANG_ENABLE_WAR_BARRIER="${SGLANG_ENABLE_WAR_BARRIER:-1}"
export SGLANG_PP_COMM_OVERLAP="${SGLANG_PP_COMM_OVERLAP:-1}"
export SGLANG_FORCE_COARSE_WAR_BARRIER="${SGLANG_FORCE_COARSE_WAR_BARRIER:-1}"
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK="${SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK:-96}"
export DEEPEP_HCCL_BUFFSIZE="${DEEPEP_HCCL_BUFFSIZE:-2500}"
export DEEP_NORMAL_MODE_USE_INT8_QUANT=1
export SGLANG_RAGGED_VERIFY_MODE=static
export HCCL_BUFFSIZE="${HCCL_BUFFSIZE:-1200}"
export SGLANG_TORCH_PROFILER_DIR="${SGLANG_TORCH_PROFILER_DIR:-/bench/profile}"
if [ "$rank" = 1 ]; then
  export VLLM_HOST_IP=177.71.21.8
else
  export VLLM_HOST_IP=177.71.21.7
fi
moe_ascend_config=${SGLANG_MOE_ASCEND_CONFIG:-'{"prefill":"allgather","decode":"low_latency"}'}
args=(
  python3 -m sglang.launch_server
  --model-path "$model"
  --served-model-name flash
  --device npu
  --host 0.0.0.0
  --port 30000
  --tp-size 8
  --pp-size 2
  --ep-size 8
  --moe-a2a-backend ascend_ops
  --moe-ascend-ops-config "$moe_ascend_config"
  --attn-cp-size 8
  --enable-prefill-cp
  --cp-strategy "${SGLANG_CP_STRATEGY:-zigzag}"
  --chunked-prefill-size 32768
  --context-length 1048576
  --page-size 128
  --mem-fraction-static "${SGLANG_MEM_FRACTION:-0.80}"
  --quantization modelslim
  --attention-backend dsv4
  --kv-cache-dtype bfloat16
  --disable-radix-cache
  --disable-prefill-cuda-graph
  --cuda-graph-max-bs-decode "${SGLANG_DECODE_GRAPH_MAX_BS:-32}"
  --trust-remote-code
  --model-loader-extra-config '{"enable_multithread_load":false,"num_threads":1}'
  --nnodes 2
  --node-rank "$rank"
  --dist-init-addr "177.71.21.7:$port"
  --nccl-port "$port"
  --watchdog-timeout 9000
)
if [ -n "${SGLANG_ADMIN_API_KEY:-}" ]; then
  args+=(--admin-api-key "$SGLANG_ADMIN_API_KEY")
fi
if [ -n "${SGLANG_MAX_RUNNING_REQUESTS:-}" ]; then
  args+=(--max-running-requests "$SGLANG_MAX_RUNNING_REQUESTS")
fi
if [ -n "${SGLANG_MAX_PREFILL_TOKENS:-}" ]; then
  args+=(--max-prefill-tokens "$SGLANG_MAX_PREFILL_TOKENS")
fi
if [ "${SGLANG_ENABLE_MIXED_CHUNK:-0}" = 1 ]; then
  args+=(--enable-mixed-chunk)
fi
if [ "${SGLANG_ENABLE_TWO_BATCH_OVERLAP:-0}" = 1 ]; then
  args+=(--enable-two-batch-overlap)
fi
if [ "${SGLANG_ENABLE_SINGLE_BATCH_OVERLAP:-0}" = 1 ]; then
  args+=(--enable-single-batch-overlap)
fi
if [ -n "${SGLANG_SCHEDULE_POLICY:-}" ]; then
  args+=(--schedule-policy "$SGLANG_SCHEDULE_POLICY")
fi
if [ -n "${SGLANG_PREFILL_DECODE_INTERVAL:-}" ]; then
  args+=(--prefill-decode-interval "$SGLANG_PREFILL_DECODE_INTERVAL")
fi
if [ -n "${SGLANG_PREFILL_DECODE_INTERVAL_MIN_BS:-}" ]; then
  args+=(--prefill-decode-interval-min-bs "$SGLANG_PREFILL_DECODE_INTERVAL_MIN_BS")
fi
if [ "$rank" = 0 ]; then
  exec "${args[@]}"
else
  exec "${args[@]}"
fi
