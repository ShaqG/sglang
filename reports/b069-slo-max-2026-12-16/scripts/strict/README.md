# B069 strict per-request SLO scripts (2026-12-22)

## Layout

- `bench-night-verify.py`: offline in-process SGLang Engine benchmark driver. Accepts `--only-cases`.
- `run_strict_16k_c3.sh`: complete B069 Engine startup + benchmark script for strict 16K/1K c3.
- `run_strict_64k_c8.sh`: complete B069 Engine startup + benchmark script for strict 64K/1K c8.
- `run_strict_128k_c6.sh`: complete B069 Engine startup + benchmark script for strict 128K/1K c6.
- `foreground_strict_16k_c3.sh`, `foreground_strict_64k_c8.sh`, `foreground_strict_128k_c6.sh`: host-side wrappers for `192.168.45.97`.

The three `run_strict_*.sh` scripts are self-contained (no shared env script); each contains all environment exports and all Engine arguments for its case. They invoke `bench-night-verify.py` with `--only-cases` so each script runs exactly one scenario.

## Layout on 192.168.45.97

Copy `scripts/strict/` to `/home/sjs/bench/night/` on the host. Because `/home/sjs` is mounted into `sjs-b069` at `/run/sjs`, the scripts are visible inside the container at `/run/sjs/bench/night/`.

## Run (host side)

```bash
cd /home/sjs/bench/night
bash foreground_strict_16k_c3.sh /home/sjs/bench/runs/final-strict-16k-c3
bash foreground_strict_64k_c8.sh /home/sjs/bench/runs/final-strict-64k-c8
bash foreground_strict_128k_c6.sh /home/sjs/bench/runs/final-strict-128k-c6
```

Only one 8-NPU Engine should run at a time.

## Actual measurement notes

- 16K c3 result was captured as part of the 2026-12-22 night sweep (`night-20261222-175655`); that Engine was started without an explicit `--port` (framework default 30000).
- 64K c8 and 128K c6 results were captured in the follow-up run (`remaining-20261222-201520`) on dedicated port 39088.
- All other ServerArgs and environment variables are identical between the two runs. Port selection is not part of the measured performance.
- Per-request SLO: TTFT < 30 s for every request; TPOT < 20 ms (16K) or < 50 ms (64K/128K) for every request. Final strict cases all have 0 violations.
