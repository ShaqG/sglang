import json, statistics, sys
from pathlib import Path
from types import SimpleNamespace as NS

import torch, torch_npu, deep_gemm

sys.path.insert(0, "/home/sjs/dsv41_dg/prof_b970/fixed/test/manual/kernels")
sys.path.insert(0, "/home/sjs/dsv41_dg/prof_b970/fixed/python")
from test_npu_dsv41_gemm import capture, time_graph
from sglang.kernels.ops.gemm.npu_deep_gemm import npu_bf16_gemm
from sglang.srt.hardware_backend.npu.dsv4.gemm import (
    apply_fp8_projection,
    prepare_fp8_projection,
    quantize_fp8_activation,
)

torch.npu.set_device(0)
torch.manual_seed(20261225)
bf = torch.bfloat16
fp = torch.float8_e4m3fn
sf = torch.float8_e8m0fnu

def rnd(*shape):
    return torch.randn(*shape, dtype=bf, device="npu") * 0.08

def quant(x):
    return torch.ops.npu.npu_dynamic_mx_quant(x, dst_type=fp)

def make_weight(n, k):
    w, s = quant(rnd(n, k))
    layer = NS(weight=w.T, weight_scale_inv=s.transpose(0, 1))
    layer._npu_deepgemm_weight = prepare_fp8_projection(layer, input_size=k, output_size=n)
    assert layer._npu_deepgemm_weight is not None
    return layer

def cann_quant_linear(x, layer):
    q, s = quant(x)
    return torch.ops.npu.npu_quant_matmul(
        q, layer.weight, scale=layer.weight_scale_inv, scale_dtype=sf,
        pertoken_scale=s, pertoken_scale_dtype=sf, output_dtype=bf, group_sizes=(1, 1, 32),
    )

def graph_time(func, iters=80):
    g, _ = capture(func)
    times = [time_graph(g, iters) for _ in range(9)]
    return round(statistics.median(times), 3)

out_dir = Path("/home/sjs/dsv41_dg/prof_b970/fixed_ops_graph")
out_dir.mkdir(parents=True, exist_ok=True)
metrics = {}
cases = []

# LM head M=32
w_lm = rnd(129280, 5120)
x_lm = rnd(32, 5120)
cann_lm = lambda: (x_lm.to(bf) @ w_lm.T).float()
fixed_lm = lambda: npu_bf16_gemm(x_lm, w_lm, out_dtype=torch.float32)
metrics["lm_head_m32"] = {"cann_us": graph_time(cann_lm), "deepgemm_us": graph_time(fixed_lm)}
cases.append(("lm_head_m32", cann_lm, fixed_lm))

# Shared WQ-B pair M=512
attn_wq = make_weight(32768, 1280)
idx_wq = make_weight(4096, 1280)
x_wq = rnd(512, 1280)
def cann_wq():
    return cann_quant_linear(x_wq, attn_wq), cann_quant_linear(x_wq, idx_wq)
def fixed_wq():
    shared = quantize_fp8_activation(x_wq)
    assert shared is not None
    return apply_fp8_projection(attn_wq, shared)[0], apply_fp8_projection(idx_wq, shared)[0]
metrics["shared_wq_b_m512"] = {"cann_us": graph_time(cann_wq), "deepgemm_us": graph_time(fixed_wq)}
cases.append(("shared_wq_b_m512", cann_wq, fixed_wq))

# Engram M=1 and M=8
eng_wkv = make_weight(25600, 6144)
for m in (1, 8):
    x = rnd(m, 6144)
    cann = lambda x=x: cann_quant_linear(x, eng_wkv)
    fixed = lambda x=x: apply_fp8_projection(eng_wkv, x)[0]
    key = f"engram_wkv_m{m}"
    metrics[key] = {"cann_us": graph_time(cann), "deepgemm_us": graph_time(fixed)}
    cases.append((key, cann, fixed))

graphs = {}
for key, cann, fixed in cases:
    graphs[(key, "cann")] = capture(cann)[0]
    graphs[(key, "fixed")] = capture(fixed)[0]
torch.npu.synchronize()

prof = torch_npu.profiler.profile(
    activities=[torch_npu.profiler.ProfilerActivity.CPU, torch_npu.profiler.ProfilerActivity.NPU],
    record_shapes=True, with_stack=False,
    experimental_config=torch_npu.profiler._ExperimentalConfig(
        export_type=[torch_npu.profiler.ExportType.Text],
        profiler_level=torch_npu.profiler.ProfilerLevel.Level1,
        aic_metrics=torch_npu.profiler.AiCMetrics.PipeUtilization,
        data_simplification=False,
    ),
    on_trace_ready=torch_npu.profiler.tensorboard_trace_handler(str(out_dir)),
)
with torch.inference_mode(), prof:
    for key, _, _ in cases:
        for side in ("cann", "fixed"):
            label = f"{key}_{side}"
            g = graphs[(key, side)]
            for _ in range(3):
                g.replay()
            torch.npu.synchronize()
            with torch.profiler.record_function(label):
                for _ in range(10):
                    g.replay()
                torch.npu.synchronize()

(out_dir / "metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")
print(json.dumps(metrics, indent=2), flush=True)
print("captured_graph", flush=True)
