#!/bin/bash
set -e
BASE=/home/sjs/engram-profiler
rm -rf $BASE/overlay/skn
mkdir -p $BASE/overlay/skn
curl -fsSL https://raw.githubusercontent.com/ShaqG/sglang/perf/npu-engram-tilelang-assets/docs/assets/engram/profiler/skn_min.tgz -o $BASE/skn_min.tgz
tar -xzf $BASE/skn_min.tgz -C $BASE/overlay/skn
find $BASE/overlay/skn -name '*.py' | wc -l
docker run --rm --network host --privileged --ipc=host \
  -e ASCEND_VISIBLE_DEVICES=0 \
  -v /home/sjs/engram-profiler:/home/sjs/engram-profiler \
  -v /usr/local/Ascend/driver:/usr/local/Ascend/driver:ro \
  -v /usr/local/bin/npu-smi:/usr/local/bin/npu-smi:ro \
  -v /usr/local/dcmi:/usr/local/dcmi:ro \
  -v /etc/ascend_install.info:/etc/ascend_install.info:ro \
  -v /usr/local/Ascend/firmware:/usr/local/Ascend/firmware:ro \
  -v /usr/local/sbin:/usr/local/sbin:ro \
  quay.nju.edu.cn/ascend/vllm-ascend:nightly-main-a5-openeuler bash -lc '
set -e
source /usr/local/Ascend/ascend-toolkit/set_env.sh 2>/dev/null || true
echo "ASCEND_HOME_PATH=$ASCEND_HOME_PATH"
ls -l $ASCEND_HOME_PATH/asc/include/c_api/asc_simd.h $ASCEND_HOME_PATH/aarch64-linux/asc/include/c_api/asc_simd.h 2>&1 || true
export PYTHONPATH=/home/sjs/engram-profiler/overlay/skn
python3 - <<"PY"
import sys, os, torch, torch_npu
print("torch", torch.__version__, "torch_npu", torch_npu.__version__)
from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available, tilelang_arch35_api_ready
print("tilelang_available", tilelang_available(), "arch35_api_ready", tilelang_arch35_api_ready())
from sgl_kernel_npu.operators.engram import engram_gate_fwd, fused_weight
print("ops", engram_gate_fwd, fused_weight)
from sgl_kernel_npu.operators.utils.generation import get_hardware
print("hardware", get_hardware())
PY
'
