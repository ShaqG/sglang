# SGLang 昇腾推理设计笔记

两类问题经常出现在同一条推理链路里。第一类是 MoE 的分发和合并能否在不同阶段共用资源。第二类是长上下文的索引和融合计算能否在输入变化后仍然给出正确结果。下面按问题组织设计、实现和验证记录。

| 我想查什么 | 从哪里读 |
| --- | --- |
| 预填充正常，第一次解码却失败。两个阶段应该共享哪些状态？ | [Ascend Ops 与 MegaMoE 的通信设计](moe.md) |
| Page8 和短追加重打分谁先执行？哪些输入会回退？图刷新后怎样保持地址稳定？ | [DeepSeek-V4.1 在 A3 上的索引与计算优化](a3.md) |
| 如何核对 16K 的性能数据？输出 token 一致时，为什么还要比较 logprob？ | [回归测试、精度对照与稳态性能](validation.md) |

## 代码版本

本文记录下列合入版本的行为。社区主线和 Ascend 发布分支独立演进，复查时请从对应的固定提交进入源码。

| 变更 | 目标分支 | 合入提交 | ShaqG 的贡献 |
| --- | --- | --- | --- |
| [Ascend Ops 后端 #46282](https://github.com/sgl-project/sglang/pull/46282) | `sgl-project/sglang:main` | [`bacf65f8f1`](https://github.com/sgl-project/sglang/commit/bacf65f8f1cd24744aa60d735f4ecb8b7cb50d76) | 共同署名，参与低延迟解码、填充缓冲区复用和 MXFP8 适配 |
| [MegaMoE #50691](https://github.com/sgl-project/sglang/pull/50691) | `sgl-project/sglang:main` | [`f8130d045d`](https://github.com/sgl-project/sglang/commit/f8130d045d139c0ac1ccf08caa2032d59d5952fe) | 共同署名，参与双阶段缓冲区共享、算子兼容和权重加载改进 |
| [配置说明 #57259](https://github.com/sgl-project/sglang/pull/57259) | `sgl-project/sglang:main` | [`09277dadfb`](https://github.com/sgl-project/sglang/commit/09277dadfbabbf5ff1a58c6ab7f8f4c76094c379) | 提交后端选择、默认参数及适用条件说明 |
| [DeepSeek-V4.1 A3 优化 #1589](https://github.com/Ascend/sglang/pull/1589) | `Ascend/sglang:release/20261215` | [`f6040f25d9`](https://github.com/Ascend/sglang/commit/f6040f25d9c3e008d97145c8f9fc293bf4ae84b7) | 提交 Page8 索引、短追加重打分、融合 GMM1 调度及相关测试 |

## 配套资料

- 选择后端时，先读[专家并行指南](https://github.com/sgl-project/sglang/blob/09277dadfbabbf5ff1a58c6ab7f8f4c76094c379/docs/docs/advanced_features/expert_parallelism.mdx)，再查[昇腾功能矩阵](https://github.com/sgl-project/sglang/blob/09277dadfbabbf5ff1a58c6ab7f8f4c76094c379/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)中的参数限制。
- 排查路由顺序和权重应用时，可用 [MoE RouteCheck](https://github.com/ShaqG/moe-routecheck) 在合成输入上对照 CPU 参考结果。
- 分析长提示词对短请求的影响时，可用 [Prefill Interference Lab](https://github.com/ShaqG/prefill-interference-lab) 对齐两轮请求时间线。这类实验衡量排队和流式响应，与下文的稳态解码耗时分开解读。
