# Ascend Ops 与 MegaMoE 的通信设计

[返回目录](README.md) · [回归测试与实测数据](validation.md)

在 A5 上，预填充和解码分别启用 `fused_op` 时可以工作，同时启用却可能在第一次解码时报出 `Failed to get peermem base`。关闭图模式后仍能复现。这条线索把排查范围缩小到了两个阶段共同依赖的通信资源。复现场景见[双阶段缓冲区修复记录](https://github.com/chenxu214/ci_sglang/pull/24)。

本文以 [SGLang #50691](https://github.com/sgl-project/sglang/pull/50691) 合入时的代码为准。设计的关键是区分**一次前向计算的路由状态、每个阶段的准入上限，以及专家并行组拥有的通信缓冲区**。

## 1. 谁决定执行路径

`AscendOpsDispatcher.dispatch` 先判断所处阶段，再查相应配置。图捕获可能把普通的 extend 标记清零，所以预填充图作用域同样参与判断。只读 extend 标记会让预填充图误用解码的容量上限。

| 阶段 | 默认路径 | 其他选项 | 主要约束 |
| --- | --- | --- | --- |
| 预填充 | `alltoallv` | `allgather`、`fused_op` | `allgather` 要求 TP 与 EP 相等，专家连续放置 |
| 解码 | `low_latency` | `fused_op` | 低延迟路径走 MC2 分发与合并，路由元数据随本次前向传递 |
| 任一阶段选择融合 | 由该阶段的配置决定 | 可只启用一个阶段 | EP 至少为 2，专家均匀切分，无融合共享专家，使用门控 FFN |

TP 表示张量并行，EP 表示专家并行。融合路径还要求权重作用在专家输出上，并由算子返回合并结果。相关约束见[初始化检查](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L197-L245)和[配置说明](https://github.com/sgl-project/sglang/blob/09277dadfbabbf5ff1a58c6ab7f8f4c76094c379/docs/docs/hardware-platforms/ascend-npus/reference/support_features.mdx)。

```mermaid
flowchart TD
    I["隐状态、专家编号、Top-K 权重"] --> D{"按阶段选择后端"}
    D -->|"预填充，非融合"| P["AllGather 或 AllToAllV"]
    D -->|"解码，非融合"| M["MC2 分发"]
    P --> E["专家计算"]
    M --> E
    E --> C["按本次 forward_state 合并"]
    D -->|"fused_op"| F["检查本阶段每个 rank 的行数"]
    F -->|"未超限"| G["MegaMoE 共用 EP 缓冲区，完成分发、计算和合并"]
    F -->|"超限"| X["报告阶段、实际行数和上限"]
    G --> O["返回有效输出"]
    C --> O
```

[分发与合并代码](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L252-L331)按 `forward_state` 的实际类型选择合并函数。MegaMoE 已经完成合并，框架直接返回结果。MC2 则需要将本批次的路由、权重、通信辅助信息和活动掩码交给合并算子。两条路径都只应用一次路由权重。

## 2. 共享缓冲区，分阶段检查容量

旧实现把阶段容量纳入缓冲区的标识。两阶段上限不同时，一个 EP 进程组会创建两个缓冲区，而该版本的通信提供方按进程组注册对端内存。第二次分配可能拿不到对端基地址。

合入方案把职责分成三层。

| 生命周期 | 保存的信息 | 使用位置 |
| --- | --- | --- |
| 配置初始化 | 预填充与解码各自的容量上限 | 分发器根据启用融合的阶段计算共享容量，取其中最大值 |
| 每次前向 | 当前阶段、实际行数、专家编号与权重 | 分发前按当前阶段校验。通过后，`_MegaMoEState` 只传递执行所需的共享容量 `buffer_capacity` |
| EP 进程组 | 对称通信缓冲区 | 以进程组为键按需创建，分发器缓存引用。销毁前同步设备，再释放资源 |

[缓冲区创建与释放](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L40-L90)依赖同组的专家布局、Top-K 和量化配置在模型加载后保持固定。不同模型共用同一进程组时，需要先核对这些条件。A3 发布版采取的主模型与草稿模型配置见 [A3 设计](a3.md)。

### 用一个小例子检查边界

[现有回归用例](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/test/registered/unit/moe/test_ascend_ops.py#L63-L100)把预填充容量设为 4，解码容量设为 1。共享缓冲区容量是 4。

| 输入 | 当前上限 | 预期行为 |
| --- | ---: | --- |
| 普通解码，1 行 | 1 | 通过，前向状态中的共享容量为 4 |
| 普通解码，2 行 | 1 | 拒绝，错误中包含解码阶段和上限 1 |
| 预填充图捕获，2 行，extend 标记为假 | 4 | 通过，前向状态中的共享容量仍为 4 |

如果直接拿共享容量做准入判断，第二行就会错误放行。如果阶段判断遗漏图作用域，第三行就会错误拒绝。启用注意力数据并行时，[该版本的检查](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L296-L322)还会比较本地行数和提供的各数据并行 rank 行数，取最大值。

## 3. 填充行怎样退出计算

- **MC2 解码**按填充批量、隐藏维度和 Top-K 宽度复用缓冲区。假设连续两批的有效行数为 5 和 2，均补齐至 8 行。第二批要清理原先第 3 至 5 行的值和活动标记。合并完成后仅返回 2 行。参见[填充与合并](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L437-L499)。
- **MegaMoE** 会给无效行写入合法、互异的占位专家编号，并把路由权重清零。arch22 补齐到共享容量并传入活动掩码。arch35 接受本地行数，空 rank 仍保留一个零权重占位行以参加集合通信。参见[输入准备](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L221-L242)。

## 4. MXFP8 的载荷和缩放因子

[MC2 分发](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L351-L435)按数据类型选择量化模式。BF16、INT8、MXFP8 分别对应 0、2、4。MXFP8 路径需要显式指定输出类型为 `float8_e4m3fn`，否则可能得到 INT8 载荷和 E8M0 缩放因子的错误组合。

当隐藏维度为 `H`，分发后有 `A` 行时，缩放因子从 `[A, H/32]` 重排为 `[A, H/64, 2]`。例如 `H = 4096` 时，每行 128 个值重排为 64 对。该路径要求 `H` 为 64 的倍数。排查时应同时检查载荷类型、缩放因子类型和形状。

[低延迟路径的初始验证](https://github.com/chenxu214/ci_sglang/pull/5)与 [MXFP8 修复](https://github.com/chenxu214/ci_sglang/pull/10)记录了开发过程。部署参数请以对应版本的[主线实现](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L333-L349)为准。
