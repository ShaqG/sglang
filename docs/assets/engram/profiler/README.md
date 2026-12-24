# Engram TileLang profiler traces (Ascend 950)

Generated from real `torch_npu.profiler` captures on Ascend 950 (`rack13os4`, CANN 9.3.0.P250, `torch_npu 2.13.0.post1+dev20261216`), shape `T=24, D=5120, BF16`, 20 steady-state calls per case.

## How to view (Perfetto)

1. Open <https://ui.perfetto.dev/>
2. Click **Open trace file** and choose one of the `*_compare_trace.json` files, or use the direct link:

```text
https://ui.perfetto.dev/#!/?url=https://raw.githubusercontent.com/ShaqG/sglang/perf/npu-engram-tilelang-assets/docs/assets/engram/profiler/traces/compare/engram_gate_eager_compare_trace.json
```

(The `url` query parameter must be URL-encoded if copied from a browser.)

Files:

- `traces/compare/engram_gate_eager_compare_trace.json`: PyTorch reference vs TileLang `engram_gate_fwd`, one representative eager call per side, both shifted to `t=0`.
- `traces/compare/fused_weight_eager_compare_trace.json`: same for `fused_weight`.
- `traces/compare/engram_gate_graph_compare_trace.json`: PyTorch reference vs TileLang `engram_gate_fwd`, 20 NPUGraph replay calls.
- `traces/compare/fused_weight_graph_compare_trace.json`: same for `fused_weight`.
- `traces/raw/` and `traces/raw_graph/`: original unmodified `trace_view.json` exports from the four eager and four graph replay profiler runs.

In Perfetto, inspect:

- `Ascend Hardware` -> `device kernels`: kernel count and duration sequence.
- `Free inside call` / `Free inside replay window`: idle gaps between kernels.
- `Call window summary` / `Replay window summary`: per-side total device time and internal Free time.

## Summary used for PR evidence

| Case | PyTorch kernels | TileLang kernels | PyTorch device time | TileLang device time | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `engram_gate_fwd` eager, 1 call | 30 | 1 | 79.311 us | 4.259 us | 18.62x |
| `fused_weight` eager, 1 call | 3 | 1 | 4.996 us | 2.064 us | 2.42x |
| `engram_gate_fwd` graph replay x20 | 600 | 20 | 1357.429 us | 76.369 us | 17.78x |
| `fused_weight` graph replay x20 | 60 | 20 | 81.006 us | 36.201 us | 2.24x |

For the 20-call aggregate profiler statistics (`op_statistic.csv`), the per-call averages are:
- `engram_gate_fwd`: TileLang **4.513 us** / 1 kernel vs PyTorch **79.190 us** / 30 kernels (**17.55x**).
- `fused_weight`: TileLang **2.216 us** / 1 kernel vs PyTorch **5.078 us** / 3 kernels (**2.29x**).

### Bubble / idle-gap check

Graph replay removes host launch gaps. Inside the graph replay kernel window (excluding replay start/end synchronisation):
- `engram_gate_fwd`: TileLang internal `Free` **0.419 us** over 20 calls vs PyTorch **13.193 us** over 600 kernels.
- `fused_weight`: TileLang internal `Free` **0.418 us** over 20 calls vs PyTorch **1.299 us** over 60 kernels.

The TileLang graph trace has exactly one kernel per call and no new inter-kernel bubbles. The raw graph trace `Free` lane also contains the capture harness's replay-start wait (3.3-3.5 us) and final synchronisation (~0.7 us); these are outside the kernel window and are not kernel bubbles.

