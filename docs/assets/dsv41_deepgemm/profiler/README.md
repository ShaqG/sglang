# DSV4.1-Flash DeepGEMM Ascend profiling evidence

Generated from real `torch_npu.profiler` captures on Ascend 950 (`rack16os6`, CANN 9.3.0.P250, 8x Ascend 950DT, 32 AI Cores/card).

## Importing traces into Perfetto

Open <https://ui.perfetto.dev/>, click **Open trace file**, and select any `traces/compare/*_compare_trace.json`.

In each comparison trace:

- Expand the `[CANN]` and `[DeepGEMM]` tracks to inspect kernel counts and durations.
- Expand the `[CANN OFF]`, `[b970 ON]`, and `[cbed02f111 default]` tracks for full-model prefill and decode windows.
- The `DeepGEMM calls` tracks isolate all DeepGEMM kernels in the selected window.

## Files

- `traces/compare/dsv41_lm_head_m32_compare_trace.json`: LM head BF16->FP32 at M=32, CANN vs DeepGEMM graph replay.
- `traces/compare/dsv41_shared_wq_b_m512_compare_trace.json`: attention + indexer WQ-B at M=512 sharing one activation quantization.
- `traces/compare/dsv41_engram_wkv_m1_compare_trace.json`: Engram WKV at M=1.
- `traces/compare/dsv41_engram_wkv_m8_compare_trace.json`: Engram WKV at M=8.
- `traces/compare/dsv41_full_model_prefill_chunk_compare_trace.json`: one representative 512-token prefill chunk from each full-model run (CANN OFF vs b970 ON vs cbed02f111 default).
- `traces/compare/dsv41_full_model_decode_cycle_compare_trace.json`: one representative decode verify cycle from each full-model run.
- `traces/raw/dsv41_operator_graph_raw_trace.json`: unmodified operator-level graph replay trace.
- `metrics.json` / `metrics.csv`: complete measured metrics.
