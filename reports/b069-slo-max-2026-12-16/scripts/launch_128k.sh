#!/usr/bin/env bash
# 128K/1K service: concurrency 8, 0% cache, context length 262144
# Self-contained B069 service startup script. No shared env script is required.
# Image: swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.2.0-950-B069
# Model: /home/weight/DeepSeek-V4.1-Flash-1017
# Run inside the B069 container.
set -eo pipefail
source /usr/local/Ascend/ascend-toolkit/set_env.sh
if [ -r /usr/local/Ascend/nnal/atb/set_env.sh ]; then
  set +u
  source /usr/local/Ascend/nnal/atb/set_env.sh
  set -u
fi

export PYTHONPATH=/sgl-workspace/sglang/python${PYTHONPATH:+:$PYTHONPATH}
export PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HCCL_SOCKET_IFNAME=lo GLOO_SOCKET_IFNAME=lo HCCL_OP_EXPANSION_MODE=AIV
export HCCL_CONNECT_TIMEOUT=300 HCCL_EXEC_TIMEOUT=1800 HCCL_BUFFSIZE=400
export PYTORCH_NPU_ALLOC_CONF=expandable_segments:True STREAMS_PER_DEVICE=32
export SGLANG_SET_CPU_AFFINITY=1 TASK_QUEUE_ENABLE=1 INF_NAN_MODE_FORCE_DISABLE=1
export ACL_DEVICE_SYNC_TIMEOUT=600 TRANSFORMERS_VERBOSITY=error
export SGLANG_ENABLE_OVERLAP_PLAN_STREAM=1 SGLANG_DSV4_FP4_DEQUANT=0
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=192
export DEEPEP_HCCL_BUFFSIZE=1800 DEEPEP_NORMAL_COMBINE_ENABLE_LONG_SEQ=1
export DEEPEP_NORMAL_LONG_SEQ_ROUND=16 DEEPEP_NORMAL_LONG_SEQ_PER_ROUND_TOKENS=2048
unset SGLANG_SIMULATE_ACC_LEN SGLANG_DSPARK_SIMULATE_FOLD ASCEND_LAUNCH_BLOCKING
export SGLANG_OPT_FUSE_WQA_WKV=0 SGLANG_OPT_BF16_FP32_GEMM_ALGO=torch
export SGLANG_OPT_USE_FUSED_HASH_TOPK=0 SGLANG_OPT_USE_TILELANG_MHC_PRE=0
export SGLANG_OPT_DEEPGEMM_HC_PRENORM=0 SGLANG_OPT_USE_TILELANG_MHC_POST=0
export SGLANG_OPT_FP8_WO_A_GEMM=0

MODEL_PATH=/home/weight/DeepSeek-V4.1-Flash-1017
PORT=${PORT:-39088}

exec sglang serve \
  --model-type llm \
  --model-path "$MODEL_PATH" \
  --served-model-name dsv41 \
  --language-model-only \
  --host 127.0.0.1 \
  --port "$PORT" \
  --context-length 262144 \
  --device npu \
  --attention-backend dsv4 \
  --engram-config '{"placement":"cpu"}' \
  --tp-size 8 \
  --attn-dp-size 8 \
  --ep-size 8 \
  --enable-dp-lm-head \
  --moe-a2a-backend deepep \
  --deepep-mode auto \
  --cuda-graph-backend-prefill disabled \
  --cuda-graph-backend-decode full \
  --cuda-graph-bs-decode 1 2 4 6 8 12 \
  --page-size 128 \
  --chunked-prefill-size 131072 \
  --max-prefill-tokens 262144 \
  --prefill-decode-interval 16 \
  --mem-fraction-static 0.76 \
  --max-running-requests 96 \
  --load-balance-method round_robin \
  --random-seed 20261208 \
  --enable-metrics \
  --enable-cache-report \
  --watchdog-timeout 1800 \
  --skip-server-warmup \
  --trust-remote-code \
  --speculative-algorithm DSPARK \
  --speculative-draft-attention-backend ascend \
  --speculative-dspark-block-size 3 \
  --speculative-num-draft-tokens 4
