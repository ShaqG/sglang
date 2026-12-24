# NPU profiling notes

## Capture method

- SGLang `/start_profile` and `/stop_profile`/auto-stop path.
- Server launched with `SGLANG_ADMIN_API_KEY` and `SGLANG_TORCH_PROFILER_DIR`.
- `start_step=1`, `num_steps=8`, `activities=["CPU","GPU"]`.
- Capture workload: 131,072 input tokens / 16 output tokens, one request.
- All 16 ranks produced traces. Each parsed `trace_view.json` is about 511–542 MB.
- The representative PP0 TP0 rank trace is compressed as `profile_rank0_trace_view.json.gz` (about 32 MB).
- The capture covers two 32K prefill chunks and decode graph execution. The full 1M/22 throughput run is represented separately in `performance_matrix.csv`, `requests.csv`, and `sglang_results.json`.

## Representative rank summary

The representative trace contains 983,976 events. In the NPU/runtime event view, the dominant visible categories are synchronization/wait and communication rather than a single compute kernel:

- `Notify_Wait`: 40,002 events, about 46.4 s cumulative duration
- `NOTIFY_WAIT_SQE`: 39,627 events, about 43.5 s cumulative duration
- `Communication`: 645 events, about 3.53 s
- `Communication (Not Overlapped)`: 710 events, about 3.45 s
- `AscendCL@OpType::ALLREDUCE`: 4 events, about 2.29 s
- `AscendCL@OpType::BATCHSENDRECV`: 3 events, about 0.49 s
- `MixedQuantSparseFlashMla`: 168 events, about 0.167 s
- `QuantLightningIndexerV2`: 80 events, about 0.162 s

CPU-side operators include `step[EXTEND bs=1 toks=32768]`, Gloo send/recv, tensor allocation, indexing, and HCCL all-gather/reduce-scatter activity. The trace supports the observed bottleneck: at this long-context PP2/PCP8 configuration, synchronization and communication/overlap gaps are significant, and pushing KV occupancy higher leaves insufficient HBM headroom for HCCL dynamic buffers.

## Reproduction

```bash
# Start server with admin key and trace directory
SGLANG_ADMIN_API_KEY=profile-only \
SGLANG_TORCH_PROFILER_DIR=/bench/profile_trace_20261225 \
bash sglang-run.sh 0 29501

# Start profiling
curl -X POST http://127.0.0.1:30000/start_profile \
  -H "Authorization: Bearer profile-only" \
  -H "Content-Type: application/json" \
  -d '{"output_dir":"/bench/profile_trace_20261225","start_step":1,"num_steps":8,"activities":["CPU","GPU"]}'

# Send reduced workload
python3 sgl_bench.py sgl_profile_128k --length 131072 --out 16 --count 1 --concurrency 1 --seed 242200
```

The profiler auto-stops after the requested steps and writes `ASCEND_PROFILER_OUTPUT/trace_view.json` under the output directory.
