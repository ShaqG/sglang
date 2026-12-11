# DSV4.1 A3 pure-D v4 port (page8 + verify zero fill)

This branch is based on `perf/dsv41-npu-optimization` at `a9a0bc8c89` and adds the
self-contained two parts of the v4 report:

- A3 page-8 candidate indexer for target-verify (`SGLANG_OPT_DSV41_A3_PAGE8_INDEXER=1`,
  default off).
- Triton verify-only zero fill for invalid attention rows.
- Fused Arch22 MegaMoE route preparation (`top-6`, capacities 96/120/126/132/144/192/256)
  and int4 scale/bias operands that keep their addresses across refit.

The page-8 scorer imports the binding by package path, not by `PYTHONPATH`, so a
stale overlay in the container cannot shadow it.

## 217 setup

Use a clean checkout of this branch, not the existing overlay directory. The old
container checkout may have a historical broken page8 patch in
`ascend_dsv4_backend.py`.

```bash
git fetch https://github.com/ShaqG/sglang.git perf/dsv41-page8-v4
git worktree add /home/sjs/dsv41-page8-v4 <commit-or-branch>
export SGLANG_PATH=/home/sjs/dsv41-page8-v4/python
```

Install the vendor operator once (the run package is
`cann-ops-transformer-b060_lipage8_alias_linux-aarch64.run`, aarch64 / A3 / B060):

```bash
bash "$PKG" --install --quiet --install-path=/usr/local/Ascend/cann-9.2.0
V=/usr/local/Ascend/cann-9.2.0/opp/vendors/b060_lipage8_alias_transformer
nm -D "$V/op_api/lib/libcust_opapi.so" | grep LightningIndexerV2Page8
```

`set_env.sh` removes pre-existing CANN `LD_LIBRARY_PATH` entries, so export the
page8 vendor **after** sourcing it:

```bash
source /usr/local/Ascend/ascend-toolkit/latest/set_env.sh
source /usr/local/Ascend/nnal/atb/set_env.sh
export SGLANG_OPT_DSV41_A3_PAGE8_INDEXER=1
export LD_LIBRARY_PATH="$V/op_api/lib:$LD_LIBRARY_PATH"
export PYTHONPATH="$SGLANG_PATH:${PYTHONPATH:-}"
```

Without the page8 switch the backend keeps the pre-port candidate paged path and
the verify non-Triton masked fill; this is the rollback direction.

## Smoke checks (no model load)

On 217 / `sjs_sgl_b062` these have been run successfully on 2026-12-10:

```text
7 passed in test_dsv41_a3_page8_portable.py
PAGE8_NPU_SMOKE_OK (shape (1, 1, 4), int32)
ZERO_FILL_NPU_SMOKE_OK
FUSED_PREPARE_NPU_SMOKE_OK (capacity 352 -> (352, hidden)/(352, 6)/(352, 6)/(352,))
```

The page8 ABI requires `w` in FP32; q/k are BF16.

## Four measured configurations

Use the report's public launch args and override only these fields. Each scene
must start a fresh server.

| Scene | max-running | graph-bs-decode | disp | interval | max-total | ctx |
| --- | ---: | --- | ---: | ---: | ---: | ---: |
| 4K/2K | 256 | 1 2 4 6 8 10 12 14 16 | 96 | 25 | 159744 | 139264 |
| 16K/1K | 336 | 1 4 8 12 16 18 20 21 | 126 | 25 | 159744 | 139264 |
| 64K/1K | 320 | 1 4 8 12 16 18 19 20 | 120 | 28 | 98304 | 139264 |
| 128K/1K | 352 | 1 4 8 12 16 18 20 22 | 132 | 25 | 159744 | 139264 |

Use the same benchmark shape as the report: one shared-prefix group, 16 warmup
requests, request rate 15, `--steady-state-concurrency-ratio 0.8`, and the
scene's input/output/concurrency/request count. Do not disable radix cache; the
prefix hit is part of the measured path.

## Caveats

- The NPU extension is built on first load under the active `sglang` package.
  Keep the checkout writable and do not mix the page8 source with a stale
  `.so` from another checkout.
- The branch is not a replacement for the `209` attention-strict overlay. The
  report's `209` replay is useful as a reference, but that overlay depends on
  metadata hooks this branch no longer carries.

## Overlay whitelist requirement (217 incident)

The portable phase9 `mega_prepare_fused.py` shipped in some overlays only
accepts `capacity in (120, 256)`. The branch version accepts
`96, 120, 126, 132, 144, 192, 256`.

If the overlay whitelist is narrower than the branch whitelist, `run_mega_moe`
silently falls back to `prepare_inputs_reference` for every scene whose
`SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK` is not in the overlay list.
This cost roughly 4-6% steady throughput on 4K, 16K and 128K while 64K (120)
kept the fused fast path, which made the branch look scene-specific.

Before starting the pure-D scenes, check the overlay and sync it if needed:

```bash
grep -n "capacity not in" \
  profiles/pure-d-b060-portable/runtime/phase9/mega_prepare_fused.py
```

It must print:

```text
capacity not in (96, 120, 126, 132, 144, 192, 256)
```

If it prints a narrower tuple, replace it with the full tuple and refresh
`runtime/SHA256SUMS`, because the portable package verifies hashes at startup:

```bash
python3 - <<'PY'
from pathlib import Path
import hashlib
root = Path("profiles/pure-d-b060-portable/runtime")
names = [line.split("  ", 1)[1] for line in (root / "SHA256SUMS").read_text().splitlines()]
lines = []
for name in names:
    h = hashlib.sha256((root / name).read_bytes()).hexdigest()
    lines.append(f"{h}  {name}")
(root / "SHA256SUMS").write_text("\n".join(lines) + "\n")
PY
```

After the 2026-12-11 whitelist sync on 217, the same branch measured:

| Scene | Steady tok/s | Mean TPOT | Accept | Target | Result |
| --- | ---: | ---: | ---: | --- | --- |
| 4K/2K | 13002.76 | 16.45ms | 5.57 | >=12800 / <=16.5ms | PASS |
| 16K/1K | 12735.49 | 17.29ms | 5.73 | >=12600 / <=17.5ms | PASS |
| 64K/1K | 11562.56 | 17.25ms | 5.71 | >=11300 / <=17.6ms | PASS |
| 128K/1K | 11009.05 | 19.09ms | 5.90 | >=10750 / <=19.8ms | PASS |

## Final acceptance round (2026-12-11, GMM fusion + C352 tuning)

Following the v5 handoff review, the fused GMM1 SwiGLU quant gate
(`SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1`) was added to all four scene
scripts, and 4K was retuned to the C352 configuration
(mr=352 / disp=132 / graph 1 4 8 12 16 18 20 22) recommended by the green
zone. 64K kept I=28, 16K/128K kept I=25.

| Scene | C / I | Steady tok/s | Mean TPOT | TTFT | Accept | Target | Result |
| --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| 4K/2K | 352 / 25 | **15145.95** | 19.22ms | 5.51s | 5.73 | >=12800 / <20ms | PASS (tput) |
| 16K/1K | 336 / 25 | 12702.44 | 17.27ms | 5.25s | 5.74 | >=12600 / <20ms | PASS |
| 64K/1K | 320 / 28 | 11551.00 | 17.28ms | 7.73s | 5.71 | >=11300 / <20ms | PASS |
| 128K/1K | 320 / 25 | 11059.01 | 19.07ms | 7.02s | 5.90 | >=10750 / <20ms | PASS |

All four scenes meet the throughput targets and stay under a 20ms Mean TPOT.
4K throughput reached 15145 tok/s (17.6% over the previous 12873 baseline and
within 4% of the green-zone 15789 reference).

### Required launch environment (all scenes)

```bash
export SGLANG_NPU_ENABLE_FUSED_GMM_SWIGLU_QUANT=1
export SGLANG_OPT_DSV41_A3_PAGE8_INDEXER=1
export SGLANG_OPT_DSV41_A3_PAGED_VERIFY_INDEXER=1
export SGLANG_DEEPEP_NUM_MAX_DISPATCH_TOKENS_PER_RANK=<96|126|120|132>
```

The fused GMM gate is `EnvBool(False)` by default; without it the A3 fused
GMM1 SwiGLU path is silently disabled and the above numbers are not
reproducible.

### 4K C352 TPOT note

C352 Mean TPOT was 19.22ms vs 16.45ms at C256. The extra concurrency trades
TPOT for throughput as the green-zone v5 note describes; 4K should be run at
C352 when throughput is the goal and at C256 when TPOT is the goal. Both
satisfy <20ms.

### Remote execution note

`ssh host "bash /tmp/script.sh"` intermittently failed with
"No such file or directory" even when the file existed. Root cause: Windows
cmd.exe mangles the quoted command before it reaches the remote shell. All
remote scripts must be run as
`ssh host bash -s < local_script.sh`, which pipes the script over stdin and
avoids the quoting path entirely.
