# Single-node Engram side-stream profiling (Ascend 950)

This document records the measurements behind the single-node MemFabric MTE Engram side-stream changes on `dsv41-perf-1202`.

## Test configuration

- Host: `177.71.21.6`, 8 × Ascend950DT_9581, TP8 / DP8 / EP8
- Model: `/mnt/weight/DeepSeek-V4.1-Flash-1214`
- Image: `swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang:cann9.3.0.P250-950-20261223`
- Engram pool: `--engram-config '{"placement":"cpu","pool":{"executor":"mte"}}'`
- Common switches: `SGLANG_NPU_ENGRAM_OFFLOAD_PREFETCH=1`, `SGLANG_NPU_ENGRAM_OFFLOAD_FUSED_LOOKUP=1`, `SGLANG_NPU_ENGRAM_WKV_SHARE_GATHER_STREAM=1`
- OFF baseline: `SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM=0`
- ON: `SGLANG_NPU_ENGRAM_WKV_SIDE_STREAM=1` plus deferred layer-14 prefetch in eager extend

All timings below are CANN device-trace medians from `torch_npu.profiler` (`op_summary`), not wall-clock estimates. The baseline and ON runs use identical launch arguments except the side-stream switch.

## Visual evidence

### DSpark verify: WKV moves from main stream to side stream

![Verify timeline](engram_side_stream_verify_timeline.png)

### Eager extend: hash, gather and WKV overlap dense compute

![Extend timeline](engram_side_stream_extend_timeline.png)

### Summary

![Summary](engram_side_stream_summary.png)

## Measured results

### Verify (88 steps = 8 devices × 11)

| Metric (µs, median unless noted) | OFF | ON |
|---|---:|---:|
| WKV projection (2 layers) | 134.49 | 197.40 |
| WKV overlap with main-stream compute | 0% | **100%** |
| Gate-1 + gate-14 main-stream gap | 138.97 | **4.29** |
| History update | 20.05 (Torch chain) | **3.62** (single Triton kernel) |
| Hash overlap with main-stream compute | 95.4% | 96.2% |
| Lookup overlap with main-stream compute | 100% | 100% |
| Adjacent verify period | 22,419.47 | **22,295.33** |

The WKV kernels take longer under concurrency (134.49 → 197.40 µs), but they are completely covered by the first main-stream MatMul. The two gate waits on the main stream drop from 139.0 to 4.3 µs (−96.9%). The verify period shortens by 124 µs (−0.55%).

The history update changes from a multi-op Torch chain to one `_engram_commit_history_kernel`. It is 20.05 → 3.62 µs (−81.9%) and overlaps other device streams 99.0% of the time (this is overlap with other streams, not main-stream compute).

### Eager extend (16 chunks = 8 devices × 2)

| Metric (µs, median unless noted) | OFF | ON (final) |
|---|---:|---:|
| Hash duration | 28.03 | 28.62 |
| Hash overlap with main-stream compute | 0% | **100%** |
| WKV duration (2 layers) | 435.95 | 443.76 |
| WKV overlap with main-stream compute | 0% | **87.4%** |
| Lookup overlap with main-stream compute | 1.4% | 49.8% |
| Two 512-token chunk total (ms) | 518.26 | **510.15** |

The final implementation starts the first Engram layer after the first mHC and defers the layer-14 prefetch until after layer 13's mHC. The two-chunk total falls by 8.1 ms (−1.56%); 7 of 8 devices measure 509.6–510.4 ms on the final version. One device had a 749.8 ms scheduler stall in chunk 1 and is not representative; the 8-device median is robust.

Earlier eager prefetch (all layers submitted after the first mHC) gave 90.9% WKV overlap and 514.44 ms for the two chunks. Deferring layer 14 trades a small amount of nominal overlap for 4.3 ms faster chunks and avoids competing with the dense front layers.

## A/B consistency checks

### Output correctness

- DSpark verify/extend A/B: 46/46 paired waves had identical output hashes and `spec_verify_ct` between OFF and ON in the profile sweep (298/298 request hashes matched). The two-round OFF/ON run matched 84/84 paired waves (504/504 request hashes), and the three-round cand1/cand3 run matched 126/126 paired waves (756/756 request hashes).
- Unit tests (remote `cand3_src`, same SHA-256 as the submitted source):
  - `43 passed, 1 skipped, 23 subtests passed`
  - `test_engram_wkv_side_stream.py`, `test_engram_offload_backend.py`, `test_dspark_engram_commit_in_graph.py`

### End-to-end alternating runs

The host shows a ~200 ms bimodal scheduler jitter. Clean-wave statistics below exclude pairs whose absolute delta exceeds 50 ms; raw means are not reliable.

cand1 (eager prefetch all layers) vs cand3 (deferred layer 14), 3 alternating rounds:

| Scenario | Clean pairs | cand1 median | cand3 median | Paired median delta |
|---|---:|---:|---:|---:|
| 512 → 1 prefill | 36 | 230.5 ms | 228.4 ms | −1.19 ms (−0.92%) |
| 512 → 1 prefill × 8 | 22 | 244.6 ms | 245.5 ms | +1.04 ms (+0.37%) |
| 64 → 128 decode × 8 | 19 | 1573.0 ms | 1572.2 ms | +0.02 ms (−0.05%) |
| 64 → 1 decode × 8 | 13 | 249.6 ms | 253.7 ms | +3.95 ms (+1.64%) |

OFF vs ON (two alternating rounds):

| Scenario | Clean pairs | OFF median | ON median | Paired median delta |
|---|---:|---:|---:|---:|
| 512 → 1 prefill | 24 | 231.3 ms | 231.9 ms | +1.52 ms (+0.26%) |
| 512 → 1 prefill × 8 | 14 | 249.9 ms | 244.8 ms | −3.50 ms (−2.05%) |
| 64 → 128 decode × 8 | 11 | 1584.1 ms | 1575.9 ms | −9.44 ms (−0.51%) |
| 64 → 1 decode × 8 | 9 | 233.8 ms | 227.4 ms | −4.46 ms (−2.75%) |

These end-to-end intervals mostly include zero because of the scheduler jitter. The reproducible benefit is in device-time overlap and the critical-path gap; the wave-level A/B is consistent with no regression and a small prefill improvement.

## Scope and limitations

- Non-speculative `ForwardMode.DECODE` was profiled separately: WKV overlap improves from 0% to 99.5%, but the step period is neutral (11,742 → 11,747 µs) because concurrent compute contention adds about the same time back on the main stream.
- Pure non-speculative decode itself has run-to-run numeric non-determinism: two OFF restarts matched only 37/48 requests token-for-token (ON/ON: 39/48). The spec decode/verify/extend paths used for the correctness checks above are deterministic and matched 100%.
- The Engram gate remains on the main stream because it consumes the current layer hidden state; moving it would require a bidirectional join.
- Only single-node MemFabric MTE is covered. AICPU and multi-node pools are out of scope.

