# Customer reproduction notes

## Exact tested environment

Use the image by digest, not the mutable tag:

```text
swr.cn-southwest-2.myhuaweicloud.com/base_image/dockerhub/lmsysorg/sglang@sha256:8fcca7c0a4e222c2e8ae531eaac139d8d4293254110c7e97bc56ce83a08d5158
```

- Local image ID: `sha256:b7ffbe8aa598fb5f4d14e4e46908d0c2bb2a72a3ef46d3abbdfc5eae9c5f311e`
- Image tag: `lmsysorg/sglang:cann9.3.0.P250-950-test1`
- SGLang package version: `1.0.2.dev463+geaf39e079`
- Upstream SGLang commit embedded in the image: `eaf39e07984afcac70706ab8f0f9c7efd1d1fa77`
- Hardware: two nodes, eight Ascend 950DT NPUs each

## Compatibility patches required by this checkpoint/toolchain

Apply the four scripts in `patches/` inside the image before serving:

1. `patch-quantloader.py`: load the per-layer ModelSlim description when `config.json` only has summary metadata.
2. `patch-modelslim.py`: resolve `ffn.experts` / `mlp.experts` quantization descriptions.
3. `patch-cxx20.py`: change Triton Ascend compilation from C++17 to C++20.
4. `patch-serial-load.py`: serialize NPU H2D weight copies to avoid driver error 507899.

These are compatibility fixes for loading the new checkpoint. They do not modify model math, attention, MoE routing, scheduler, KV allocation, or graph execution logic.

## Relation to sgl-project/sglang main

At the time of this note, `sgl-project/sglang` main was `a894e0f7d2f3b5cf307525fd511fea9154d53a63`. The embedded SGLang commit `eaf39e079` is its ancestor, and main is **383 commits ahead**.

The current main tree contains NPU support, DeepSeek-V4 support, and `SGLANG_PP_COMM_OVERLAP`, so a main-based build is technically possible. It is not the same software version as the tested image. Current main still did not contain the exact per-layer ModelSlim incomplete-config fix, the `ffn.experts` fallback, or the serialized NPU load change used here. The Triton C++20 fix lives in the image's Triton package, outside the SGLang repository.

Therefore:

- **For reproducing the reported numbers:** use the pinned image digest, these patches, the launch script, and the same workload scripts.
- **If main is required:** pin a specific main commit, rebuild an image on the same CANN/Ascend runtime, apply the compatibility patches, then rerun accuracy and the full 22-concurrency benchmark. Treat the result as a new software version until verified.

Do not export `main` without a commit hash, and do not rely on the mutable image tag alone.
