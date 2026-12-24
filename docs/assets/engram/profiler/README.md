# Engram TileLang profiler traces (Ascend 950)

Real `torch_npu.profiler` captures on Ascend 950 (`rack13os4`, CANN 9.3.0.P250, `torch_npu 2.13.0.post1+dev20261216`), shape `T=24, D=5120, BF16`, 20 steady-state calls per case.

## Direct Perfetto links

These links open the trace directly in Perfetto UI (URL-encoded `url` parameter, pinned to the trace commit):

- [engram_gate_fwd eager compare](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FShaqG%2Fsglang%2F80f4785de2f76d0c0e97b7bf7785aec8ebad0fb5%2Fdocs%2Fassets%2Fengram%2Fprofiler%2Ftraces%2Fcompare%2Fengram_gate_eager_compare_trace.json)
- [fused_weight eager compare](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FShaqG%2Fsglang%2F80f4785de2f76d0c0e97b7bf7785aec8ebad0fb5%2Fdocs%2Fassets%2Fengram%2Fprofiler%2Ftraces%2Fcompare%2Ffused_weight_eager_compare_trace.json)
- [engram_gate_fwd graph replay compare](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FShaqG%2Fsglang%2F80f4785de2f76d0c0e97b7bf7785aec8ebad0fb5%2Fdocs%2Fassets%2Fengram%2Fprofiler%2Ftraces%2Fcompare%2Fengram_gate_graph_compare_trace.json)
- [fused_weight graph replay compare](https://ui.perfetto.dev/#!/?url=https%3A%2F%2Fraw.githubusercontent.com%2FShaqG%2Fsglang%2F80f4785de2f76d0c0e97b7bf7785aec8ebad0fb5%2Fdocs%2Fassets%2Fengram%2Fprofiler%2Ftraces%2Fcompare%2Ffused_weight_graph_compare_trace.json)

Manual import: open <https://ui.perfetto.dev/>, click **Open trace file**, and select any `*_compare_trace.json` file from `traces/compare/`.

## Files

- `traces/compare/engram_gate_eager_compare_trace.json`: PyTorch reference vs TileLang `engram_gate_fwd`, one representative eager call per side, both shifted to `t=0`.
- `traces/compare/fused_weight_eager_compare_trace.json`: same for `fused_weight`.
- `traces/compare/engram_gate_graph_compare_trace.json`: PyTorch reference vs TileLang `engram_gate_fwd`, 20 NPUGraph replay calls.
- `traces/compare/fused_weight_graph_compare_trace.json`: same for `fused_weight`.
- `traces/raw/`: original unmodified eager `trace_view.json` exports.
- `traces/raw_graph/`: original unmodified NPUGraph replay `trace_view.json` exports.
- `screenshots/`: real `ui.perfetto.dev` screenshots of the four comparison traces.

## Perfetto tracks to inspect

- Kernel tracks (`PyTorch 30k/79.31us`, `TileLang 1k/4.26us`, etc.): number of kernels and device time.
- `Free` tracks: idle gaps inside the call or graph replay kernel window.
- `span` tracks: end-to-end kernel-window duration for one call or 20-call replay.

## Summary used for PR evidence

| Case | PyTorch kernels | TileLang kernels | PyTorch device time | TileLang device time | Speedup |
| --- | ---: | ---: | ---: | ---: | ---: |
| `engram_gate_fwd` eager, representative 1 call | 30 | 1 | 79.311 us | 4.259 us | 18.62x |
| `fused_weight` eager, representative 1 call | 3 | 1 | 4.996 us | 2.064 us | 2.42x |
| `engram_gate_fwd` graph replay x20 | 600 | 20 | 1357.429 us | 76.369 us | 17.78x |
| `fused_weight` graph replay x20 | 60 | 20 | 81.006 us | 36.201 us | 2.24x |

From the 20-call aggregate `op_statistic.csv` captures, the per-call averages are:
- `engram_gate_fwd`: TileLang **4.513 us** / 1 kernel vs PyTorch **79.190 us** / 30 kernels (**17.55x**).
- `fused_weight`: TileLang **2.216 us** / 1 kernel vs PyTorch **5.078 us** / 3 kernels (**2.29x**).

## Bubble / idle-gap check (NPUGraph replay)

Graph replay removes host launch gaps. Inside the replay kernel window (excluding replay start/end synchronisation):
- `engram_gate_fwd`: TileLang internal `Free` **0.419 us** over 20 kernels vs PyTorch **13.193 us** over 600 kernels.
- `fused_weight`: TileLang internal `Free` **0.418 us** over 20 kernels vs PyTorch **1.299 us** over 60 kernels.

The `Free` lane reports a ~0.022 us timestamp-quantization boundary per kernel transition, so its total scales with kernel count. The TileLang graph trace has exactly one kernel per call and no new inter-kernel bubble; PyTorch has 30x/3x as many kernel boundaries in the same replay.

The raw graph traces also contain the capture harness's replay-start wait (~3.3-3.5 us) and final synchronisation (~0.7 us) in the full `Free` lane. Those are outside the kernel window and are not bubbles introduced by the fused operator.

## Source

Trace files (pinned):
- `https://raw.githubusercontent.com/ShaqG/sglang/80f4785de2f76d0c0e97b7bf7785aec8ebad0fb5/docs/assets/engram/profiler/traces/compare/engram_gate_eager_compare_trace.json`
- `https://raw.githubusercontent.com/ShaqG/sglang/80f4785de2f76d0c0e97b7bf7785aec8ebad0fb5/docs/assets/engram/profiler/traces/compare/fused_weight_eager_compare_trace.json`
- `https://raw.githubusercontent.com/ShaqG/sglang/80f4785de2f76d0c0e97b7bf7785aec8ebad0fb5/docs/assets/engram/profiler/traces/compare/engram_gate_graph_compare_trace.json`
- `https://raw.githubusercontent.com/ShaqG/sglang/80f4785de2f76d0c0e97b7bf7785aec8ebad0fb5/docs/assets/engram/profiler/traces/compare/fused_weight_graph_compare_trace.json`
