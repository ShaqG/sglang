#!/usr/bin/env python3
"""Profile graph-replayed Engram TileLang ops vs PyTorch reference."""
import os, shutil, sys, traceback
import torch
import torch_npu

BASE = "/home/sjs/engram-profiler"
OUT = os.path.join(BASE, "profiles_graph")
os.makedirs(OUT, exist_ok=True)
torch.manual_seed(42)

from sgl_kernel_npu.operators.engram import engram_gate_fwd, fused_weight
from sgl_kernel_npu.operators.utils.generation import get_hardware
from sgl_kernel_npu.operators.utils.tilelang_utils import tilelang_available, tilelang_arch35_api_ready

print("torch", torch.__version__, "torch_npu", torch_npu.__version__, flush=True)
print("hardware", get_hardware(), "tilelang", tilelang_available(), tilelang_arch35_api_ready(), flush=True)
print("npu", torch.npu.is_available(), torch.npu.device_count(), torch.npu.get_device_name(0), flush=True)

T = 24
D = 5120
CALLS = 20

x = torch.randn(T, 4, D, dtype=torch.bfloat16, device="npu")
kv = torch.randn(T, 5, D, dtype=torch.bfloat16, device="npu")
wh = torch.randn(4, D, dtype=torch.bfloat16, device="npu")
we = torch.randn(4, D, dtype=torch.bfloat16, device="npu")
weight = wh.float() * we.float()

gate_args = (x, kv, weight, None, 1e-6, 1e-6)
gate_kwargs = dict(save_for_backward=False, image_token_mask=None, inplace=False)

fw_a = torch.randn(4, D, dtype=torch.bfloat16, device="npu")
fw_b = torch.randn(4, D, dtype=torch.bfloat16, device="npu")

cases = [
    ("engram_gate_fwd_tilelang_graph", lambda: engram_gate_fwd(*gate_args, **gate_kwargs, impl="tilelang")),
    ("engram_gate_fwd_torch_native_graph", lambda: engram_gate_fwd(*gate_args, **gate_kwargs, impl="torch_native")),
    ("fused_weight_tilelang_graph", lambda: fused_weight(fw_a, fw_b, impl="tilelang")),
    ("fused_weight_torch_native_graph", lambda: fused_weight(fw_a, fw_b, impl="torch_native")),
]

def capture_and_profile(name, fn):
    outdir = os.path.join(OUT, name)
    shutil.rmtree(outdir, ignore_errors=True)
    os.makedirs(outdir, exist_ok=True)
    # Warmup
    for _ in range(10):
        fn()
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        for _ in range(CALLS):
            fn()
    torch.npu.synchronize()
    # Warmup replay
    graph.replay()
    torch.npu.synchronize()
    with torch_npu.profiler.profile(
        activities=[torch_npu.profiler.ProfilerActivity.NPU],
        schedule=torch_npu.profiler.schedule(wait=0, warmup=0, active=1, repeat=1),
        on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(outdir),
        record_shapes=False,
        profile_memory=False,
        with_stack=False,
        with_flops=False,
        experimental_config=torch_npu.profiler._ExperimentalConfig(
            profiler_level=torch_npu.profiler.ProfilerLevel.Level2,
            aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
            l2_cache=False,
            data_simplification=False,
        ),
    ) as prof:
        graph.replay()
        torch.npu.synchronize()
        prof.step()
    print("PROFILED", name, flush=True)

for name, fn in cases:
    try:
        capture_and_profile(name, fn)
    except Exception:
        print("FAILED", name, flush=True)
        traceback.print_exc()
print("DONE", flush=True)

