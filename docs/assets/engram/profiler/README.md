# Engram TileLang operator profiler evidence (Ascend 950)

Real `torch_npu.profiler` captures on Ascend 950 (`rack13os4`, CANN 9.3.0.P250, `torch_npu 2.13.0.post1+dev20261216`), shape `T=24, D=5120, BF16`. Each case captures 20 steady-state calls and then exports one representative eager call or the 20-call NPUGraph replay window.

This is operator-level evidence for the two kernels used by the SGLang PR: `engram_gate_fwd` and `fused_weight`. In SGLang, `engram_gate_fwd` runs on every Engram forward, while `fused_weight` builds/refreshes the cached FP32 gate weight during weight setup, so its steady-state forward contribution is zero after the cache is built.

## Files

- `traces/before/` — importable Perfetto trace for the pre-migration PyTorch path.
- `traces/after/` — importable Perfetto trace for the TileLang path.
- `traces/compare/` — side-by-side trace with BEFORE and AFTER on the same time axis, aligned at `t=0`.
- `traces/raw/` — unmodified eager `trace_view.json` exports (4 runs).
- `traces/raw_graph/` — unmodified NPUGraph replay `trace_view.json` exports (4 runs).
- `metrics.json` / `metrics.csv` — parsed numbers used below.
- `scripts/` — profiler and trace-builder scripts.

## How to import and inspect

1. Open <https://ui.perfetto.dev/>.
2. Click **Open trace file** and choose a `*_compare_trace.json` file (or a `before` / `after` file).
3. Or open a pinned direct link, for example:

```text
https://ui.perfetto.dev/#!/?url=<URL-encoded raw GitHub URL of a trace JSON>
```

In Perfetto, inspect these tracks:

- `BEFORE device kernels` / `AFTER device kernels`: the actual device kernel calls. Kernel names are visible when you zoom into a short window.
- `BEFORE ...` / `AFTER ...` process names: kernel count, device time, and call/replay span.
- `BEFORE Free ...` / `AFTER Free ...`: idle gaps inside the call/replay kernel window. The raw `Free` lane also contains replay start/end synchronization outside that window; the comparison traces clip to the kernel window so the lane shows only internal gaps.

For a quick visual check, zoom to about `0–22 us` in the eager comparison trace: the BEFORE track shows the chain of `aclnn...` elementwise/reduction kernels, while the AFTER track shows one `engram_gate_fwd_kernel_asc_kernel` call. For the bubble check, use the graph comparison trace: the BEFORE replay has 600 kernels across 20 calls, while AFTER has 20 kernels across 20 calls, with lower internal `Free`.

## Summary

| Case | Before kernels | After kernels | Before device time | After device time | Device speedup | Before span | After span | Before internal Free | After internal Free |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `engram_gate_fwd` eager, 1 call | 30 | **1** | 79.311 us | **4.259 us** | **18.62x** | 207.348 us | **4.259 us** | 128.038 us | **0.000 us** |
| `fused_weight` eager, 1 call | 3 | **1** | 4.996 us | **2.064 us** | **2.42x** | 21.535 us | **2.064 us** | 16.539 us | **0.000 us** |
| `engram_gate_fwd` graph replay x20 | 600 | **20** | 1357.429 us | **76.369 us** | **17.78x** | 1370.607 us | **76.787 us** | 13.193 us | **0.419 us** |
| `fused_weight` graph replay x20 | 60 | **20** | 81.006 us | **36.201 us** | **2.24x** | 82.304 us | **36.619 us** | 1.299 us | **0.418 us** |

The eager span includes host launch gaps between kernels in the profiler trace. NPUGraph replay removes host launch gaps, so the graph traces are the direct evidence for inter-kernel bubbles.

### What the visualization proves

- **Operator replacement/fusion**: the BEFORE device-kernel track contains 30 `aclnn...` kernels for `engram_gate_fwd` (16 distinct ops) and 3 kernels for `fused_weight`. The AFTER track contains one TileLang kernel for each operator.
- **Performance benefit**: on the same device, inputs, and capture window, device time drops from `79.311 us` to `4.259 us` for `engram_gate_fwd` eager (`18.62x`) and from `1357.429 us` to `76.369 us` for the 20-call graph replay (`17.78x`). `fused_weight` drops from `4.996 us` to `2.064 us` eager (`2.42x`) and from `81.006 us` to `36.201 us` graph replay (`2.24x`).
- **No new inter-kernel bubble**: in graph replay, the AFTER timeline has exactly one kernel per call. Internal `Free` drops from `13.193 us` to `0.419 us` for gate and from `1.299 us` to `0.418 us` for fused weight. The remaining ~0.022 us per boundary is timestamp quantization; replay start/end waits are outside the clipped kernel window.
