#!/bin/bash
set -e
BASE=/home/sjs/engram-profiler
mkdir -p $BASE/logs $BASE/profiles $BASE/tilelang_cache $BASE/home
curl -fsSL "https://raw.githubusercontent.com/ShaqG/sglang/perf/npu-engram-tilelang-assets/docs/assets/engram/profiler/profile_engram_ops_v2.py?x=$(date +%s)" -o $BASE/profile_engram_ops.py
grep -n 'kv =' $BASE/profile_engram_ops.py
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
export PYTHONPATH=/home/sjs/engram-profiler/overlay/skn
export TILELANG_CACHE_DIR=/home/sjs/engram-profiler/tilelang_cache
export HOME=/home/sjs/engram-profiler/home
cd /tmp
python3 -u /home/sjs/engram-profiler/profile_engram_ops.py
' 2>&1 | tee $BASE/logs/profile_engram_ops.log
