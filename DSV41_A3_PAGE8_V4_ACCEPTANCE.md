# DSV4.1 A3 pure-D v4 acceptance on 217

Date: 2026-12-10, node `192.168.25.217`, container `sjs_sgl_b062`.
Code under test: `perf/dsv41-page8-v4` at `5d45bce58e`.
Runtime: clean branch checkout plus the phase2/3/4/6/8/9 overlay profile,
with the v4 attention patch applied as `ascend_dsv4_backend_v4.py`.

## Runtime deployment notes

- Page8 vendor library is installed at
  `/usr/local/Ascend/cann-9.2.0/opp/vendors/b060_lipage8_alias_transformer`.
- `SGLANG_OPT_DSV41_A3_PAGE8_INDEXER=1` must be exported after the CANN
  `set_env.sh` scripts, together with:
  `ASCEND_CUSTOM_OPP_PATH=<vendor>` and
  `LD_LIBRARY_PATH=<vendor>/op_api/lib:$LD_LIBRARY_PATH`.
- The existing phase6 overlay imports `Dsv41PrefillGraphMetadata`, while this
  branch removed that alias. The verification copy adds:
  `Dsv41PrefillGraphMetadata = Dsv4PrefillGraphMetadata`.
- Page8 hit markers were observed in every scene with candidate rows
  96 / 126 / 120 / 132 for 4K / 16K / 64K / 128K respectively.

## Acceptance results

All TPOT values below are the full-run Mean TPOT from the native benchmark,
matching the report's acceptance definition. Throughput is steady-state output
tok/s.

| Scene | C | I | Output tok/s | Mean TPOT ms | TTFT s | Accept | Report target tok/s | Report TPOT limit | Result |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| 4K/2K | 256 | 25 | 12314.49 | 17.41 | 5.31 | 5.42 | >= 12800 | <= 16.5 | FAIL |
| 16K/1K | 336 | 25 | 12010.05 | 18.67 | 6.28 | 5.66 | >= 12600 | <= 17.5 | FAIL |
| 64K/1K | 320 | 28 | 11562.56 | 17.25 | 7.61 | 5.71 | >= 11300 | <= 17.6 | PASS |
| 128K/1K | 320 | 25 | 10804.21 | 19.58 | 7.32 | 5.90 | >= 10750 | <= 19.8 | PASS |

Relative to the green-zone report's final measurements:

- 4K: -4.3% throughput, TPOT 17.41 vs 16.35 ms.
- 16K: -5.6% throughput, TPOT 18.67 vs 17.33 ms.
- 64K: +1.5% throughput, TPOT 17.25 vs 17.44 ms.
- 128K: -0.2% throughput, TPOT 19.58 vs 19.67 ms.

The 4K prediction acceptance of 5.42 is below the expected 5.5-5.9 range.
The other scenes are within range.

## Baseline note

Before switching branches, the old 64K service was measured on the same
workload at I=24: 11342.97 tok/s, Mean TPOT 20.75 ms, accept 5.63. The v4 run
used the report's I=28 and reached 11562.56 tok/s, 17.25 ms, accept 5.71.
This is directionally better, but it is not a strict same-parameter A/B.

## Correctness caveats

- No end-to-end logprob or output-equality check was performed.
- A standalone page8 reference comparison could not run because the isolated
  test process fails the vendor's SoC `ascend910_93` configuration check. The
  service path does execute page8, as shown by the hit markers, but that is
  not a numerical equivalence proof.
- Because 4K accept is low, do not enable page8 in the 4K profile for
  production until a same-process reference comparison or an output/logprob
  comparison is completed. The verify zero-fill path has a separate shape
  and NPU smoke check and does not change top-k selection.

## Current machine state

The benchmark server has been stopped and port 32819 is free. The original
portable package was not modified. The verification copy is at
`/home/sjs/verify-v4-217/portable-v4`, with raw logs and JSONL under
`/home/sjs/verify-v4-217/final-*`.
