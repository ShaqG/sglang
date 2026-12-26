# 99% prefix-cache-hit continuous-refill evidence

This directory contains the corrected continuous-refill experiment. Every measured run uses `count > concurrency` and a fixed worker pool that immediately refills completed requests until all requests finish.

All measured requests use exactly 1,000,000 input token IDs and 1,024 output token IDs. The first 991,232 tokens are a shared prefix; the remaining 8,768 tokens are unique per request and contain a unique 8-digit retrieval code. SGLang returned `cached_tokens=991232` for every valid measured request, so the actual cache hit ratio is 99.1232%.

SGLang launch host selection: the script exports `SGLANG_HOST_IP`, which SGLang reads in `network.py`.

Best valid run: `graph64_c80`

- `count=160`, `concurrency=80`, `continuous_refill=true`
- `cuda_graph_max_bs_decode=64`, prefix cache enabled
- Logical input throughput: 683,946.8102 tok/s
- Input QPS: 0.6839468 req/s
- Output throughput: 700.3615 tok/s
- Uncached input throughput: 5,996.8456 tok/s
- Actual cache hit ratio: 0.991232 on every request
- 160/160 valid and retrieval-correct
- TTFT median: 33.1711 s; TPOT median: 83.2259 ms
- Peak active requests: 80; time-weighted mean active requests: 78.8498

`graph64_c96` is retained as a failure record: the two-node service exited during the run and the result is invalid (`valid_correct=0`). It is not treated as a performance result.

Files:

- `sglang-run-cache99.sh`: launch script for 21.6 rank1 / 21.8 rank0
- `sgl_bench_cache99.py`: continuous-refill streaming client
- `dataset_manifest.jsonl`: exact seeds, unique needles/projects, hashes, lengths, and cache counts for the c80 run
- `raw/graph64_c64.json` and `.csv`: valid c64 run
- `raw/graph64_c80.json` and `.csv`: best valid c80 run
- `raw/graph64_c96.json` and `.csv`: invalid failure record
- `logs/sgl-rank0-graph64.log`, `logs/sgl-rank1-graph64.log`: server logs
