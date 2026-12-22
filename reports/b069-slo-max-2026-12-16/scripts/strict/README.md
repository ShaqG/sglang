# B069 strict per-request SLO scripts (2026-12-22)

## Files

### Service startup commands (HTTP mode, one self-contained script per case)

- `launch_strict_16k_c3.sh`: complete `sglang serve` startup command for 16K/1K, strict per-request SLO (concurrency 3).
- `launch_strict_64k_c8.sh`: complete `sglang serve` startup command for 64K/1K, strict per-request SLO (concurrency 8).
- `launch_strict_128k_c6.sh`: complete `sglang serve` startup command for 128K/1K, strict per-request SLO (concurrency 6).

Each launch script is self-contained (all required environment variables and all `sglang serve` arguments, no shared env script).

### Test commands (HTTP mode, run in a second terminal after the service is ready)

- `bench_strict_16k_c3.sh`
- `bench_strict_64k_c8.sh`
- `bench_strict_128k_c6.sh`
- `bench_strict_http.py`: shared standalone HTTP benchmark driver (Python standard library only; no AISBench dependency).

The benchmark driver uses the same token lengths, concurrency, 0% cache (`flush_cache` + `cached_tokens=0` check), balanced DP routing (`routed_dp_rank`), request count `4 x concurrency`, and strict per-request SLO checks (TTFT < 30s; TPOT < 20ms for 16K, < 50ms for 64K/128K).

### Combined offline in-process scripts (the scripts that produced the 2026-12-22 offline results)

- `run_strict_16k_c3.sh`
- `run_strict_64k_c8.sh`
- `run_strict_128k_c6.sh`
- `bench-night-verify.py`

The 2026-12-22 measured results in issue #1 were produced by these offline in-process Engine scripts. `launch_strict_*.sh` + `bench_strict_*.sh` are the service-separated HTTP equivalents (same model args and SLO criteria, but HTTP adds client/server communication overhead, so numbers may differ slightly from the offline in-process results).

## Layout on 192.168.45.97

Copy this directory to `/home/sjs/bench/night/` on the host. Because `/home/sjs` is mounted into `sjs-b069` at `/run/sjs`, the scripts are visible inside the container at `/run/sjs/bench/night/`.

## Run (container side)

```bash
# Terminal 1: start service
bash /run/sjs/bench/night/launch_strict_16k_c3.sh

# Terminal 2: after server is ready
bash /run/sjs/bench/night/bench_strict_16k_c3.sh /run/sjs/bench/runs/http-strict-16k-c3/results
```

For 64K use `launch_strict_64k_c8.sh` + `bench_strict_64k_c8.sh`; for 128K use `launch_strict_128k_c6.sh` + `bench_strict_128k_c6.sh`. Run only one 8-NPU service at a time.

## Actual offline measurement notes

- 16K c3 result was captured in `night-20261222-175655` (Engine started without explicit `--port`, framework default 30000).
- 64K c8 and 128K c6 results were captured in `remaining-20261222-201520` on dedicated port 39088.
- All other ServerArgs and environment variables are identical between the two runs. Port selection is not part of the measured performance.
- Per-request SLO: TTFT < 30 s for every request; TPOT < 20 ms (16K) or < 50 ms (64K/128K) for every request. Final strict cases all have 0 violations.
