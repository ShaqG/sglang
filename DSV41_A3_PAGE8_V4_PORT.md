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
