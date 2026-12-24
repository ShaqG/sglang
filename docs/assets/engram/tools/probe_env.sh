#!/bin/bash
set -e
echo "HOST=$(hostname) DATE=$(date)"
echo "--- host ---"
uname -a
ls -ld /home/sjs /home/sjs/engram-profiler || true
echo "--- container probe ---"
docker run --rm --network host --privileged --ipc=host \
  -e ASCEND_VISIBLE_DEVICES=0 \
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
echo "ASCEND_TOOLKIT_HOME=$ASCEND_TOOLKIT_HOME"
which bisheng || true
which ld.lld || true
find /usr/local/Ascend -maxdepth 4 -name asc_simd.h 2>/dev/null | head -n 5
python3 - <<"PY"
import importlib.util, inspect, sys
print("python", sys.version.split()[0])
import torch, torch_npu, tilelang
print("torch", torch.__version__, "torch_npu", torch_npu.__version__, "tilelang", tilelang.__version__)
print("npu", torch.npu.is_available(), torch.npu.device_count())
if torch.npu.is_available():
    print("soc", torch.npu.get_soc_version(), torch.npu.get_device_name(0))
    p=torch.npu.get_device_properties(0)
    print("cores", getattr(p,"cube_core_num",None), getattr(p,"vector_core_num",None))
try:
    import tilelang.ascend.language as T
    from tilelang.ascend.language import simd as S
    print("tilelang_ascend_import", True)
    req=("MixedKernel","dual_copy","alloc_l1","alloc_l0c","SimdVF","gemm")
    print("api_missing", [n for n in req if not hasattr(T,n)], "vcvt", hasattr(S,"vcvt"))
    print("gemm_clear_accum", "clear_accum" in inspect.signature(T.gemm).parameters if hasattr(T,"gemm") else None)
except Exception as e:
    print("tilelang_ascend_import_error", type(e).__name__, e)
PY
'