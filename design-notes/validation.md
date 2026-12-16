# 回归测试、精度对照与稳态性能

[返回目录](README.md) · [MoE 通信设计](moe.md) · [A3 优化设计](a3.md)

本页区分三种证据。单测检查分支和边界，固定请求的 A/B 对照检查指定输入上的输出差异，稳态压测检查给定负载下的时延与吞吐。三者各自回答不同的问题。

## 1. 如何定位回归

| 现象 | 先核对什么 | 现有代码或记录 |
| --- | --- | --- |
| 同时开启预填充、解码融合时首步失败 | 检查同一 EP 组是否创建了两个缓冲区，分发器是否仍按阶段检查上限 | [缓冲区生命周期](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/hardware_backend/npu/moe/mega_moe.py#L40-L90)、[阶段容量用例](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/test/registered/unit/moe/test_ascend_ops.py#L63-L100) |
| 批量缩小后结果异常 | 复用填充缓冲区时，上一批多出的行是否清零，活动掩码是否关闭 | [MC2 填充和裁切](https://github.com/sgl-project/sglang/blob/f8130d045d139c0ac1ccf08caa2032d59d5952fe/python/sglang/srt/layers/moe/token_dispatcher/ascend_ops.py#L437-L499) |
| 全掩码行出现有效索引 | 依次核对可见长度、启动长度和结果过滤 | [页表与索引映射单测](https://github.com/Ascend/sglang/blob/f6040f25d9c3e008d97145c8f9fc293bf4ae84b7/test/registered/unit/npu/attention/test_dsv41_a3_page8_portable.py#L33-L94) |
| 短追加出现差异 | 记录实际执行分支，再检查前缀与追加长度、候选有效性及并列分数 | [选择器单测](https://github.com/Ascend/sglang/blob/f6040f25d9c3e008d97145c8f9fc293bf4ae84b7/test/registered/unit/npu/attention/test_dsv41_a3_paged_indexer.py#L128-L138)、[重打分逻辑](https://github.com/Ascend/sglang/blob/f6040f25d9c3e008d97145c8f9fc293bf4ae84b7/python/sglang/srt/hardware_backend/npu/attention/dsv41_a3_paged_indexer.py#L215-L262) |
| 图重绑定后结果过期 | 对照 scale 和 bias 的行地址与新权重对应的值 | [现有地址断言](https://github.com/Ascend/sglang/blob/f6040f25d9c3e008d97145c8f9fc293bf4ae84b7/test/registered/unit/npu/moe/test_mega_moe_fast_prepare.py#L291-L315) |
| 开关已启用，吞吐仍低于预期 | 检查算子清单、W4A8 参数签名以及运行时实际进入的分支 | [融合调用与后续路径](https://github.com/Ascend/sglang/blob/f6040f25d9c3e008d97145c8f9fc293bf4ae84b7/python/sglang/srt/layers/moe/moe_runner/ascend.py#L294-L331) |

在对应版本的仓库根目录、已安装该版本的 Python 依赖及 pytest 的环境中，可以分别运行下面两组检查。

**社区主线 `f8130d045d`**

```sh
python -m pytest -q test/registered/unit/moe/test_ascend_ops.py
```

**Ascend 发布分支 `f6040f25d9`**

```sh
python -m pytest -q test/registered/unit/npu/attention/test_dsv41_a3_page8_portable.py test/registered/unit/npu/attention/test_dsv41_a3_paged_indexer.py
python -m pytest -q test/registered/unit/npu/moe/test_mega_moe_fast_prepare.py::TestArch22OperandCache
```

[发布 PR](https://github.com/Ascend/sglang/pull/1589)记录两份索引测试通过 9 项测试和 6 个子测试。这个数字只覆盖上面第一条发布分支命令涉及的两个文件。W4A8 地址测试单独列出。[协作仓 #30](https://github.com/chenxu214/ci_sglang/pull/30)记录的 15 项通过来自该次 Ascend Ops 验证，版本与测试范围另计。

## 2. A3 输出对照

[Ascend/sglang #1589](https://github.com/Ascend/sglang/pull/1589) 对比 `release/20261215` 基线 `2396443f0a` 和变更后的版本。模型为 DeepSeek-V4.1-Flash W4A8，启用 DSpark，TP 为 16，注意力 DP 为 16。

对照时每次请求前清空缓存，固定 `routed_dp_rank=0` 与 `cache_salt`，使用贪心解码并强制输出 32 个 token。每个输入长度各取 1 条请求。先逐个比较 token ID，再对同位置输出 token 的 logprob 求绝对差，取该序列中的最大值。

| 输入 token 数 | 相同的输出 token 数 | logprob 逐位一致 | 最大绝对差 |
| ---: | ---: | :---: | ---: |
| 5 | 32 / 32 | 是 | 0 |
| 4,096 | 32 / 32 | 是 | 0 |
| 16,384 | 32 / 32 | 否 | 0.0735 |
| 131,072 | 32 / 32 | 否 | 0.0482 |

四条请求都得到相同的输出序列。两条长输入的 logprob 有差异，在该版本打开和关闭 Page8 时观察到相同偏差。这组结果支持上述固定样本的输出一致性，无法推断其他提示词的精度，也无法单独确定长上下文数值偏差的来源。

## 3. A3 稳态性能

下表沿用 [#1589 的测试配置和结果](https://github.com/Ascend/sglang/pull/1589)。输入和输出长度以 token 计。TPOT 表示每个输出 token 的耗时，TTFT 表示首个 token 的等待时间。

| 输入 / 输出 | 配置 | 稳态吞吐（tok/s） | 稳态 TPOT（ms） | TTFT（s） | 平均接受长度 |
| --- | --- | ---: | ---: | ---: | ---: |
| 4K / 2K | C352/I25 | 15,072.81 | 19.66 | 6.05 | 5.66 |
| 16K / 1K | C352/I25 | 11,925.54 | 18.62 | 5.20 | 5.01 |
| 64K / 1K | C320/I28 | 11,314.98 | 18.11 | 8.02 | 5.70 |
| 128K / 1K | B67/C256/I13 | 11,751.73 | 18.65 | 3.14 | 7.45 |

四档请求成功率均为 100%，稳态 TPOT 均低于 20 ms。**16K 一行在最终 PR 头提交 `6969abda43` 上复测，1,024 个请求全部成功。** 另外三档来自该 PR 所列的前期测试。各档负载与运行参数不同，不能用行间吞吐差异计算某一项优化的加速比。

### 复测时需要保存的条件

1. 记录基线与候选的完整提交、模型与量化格式、并行规模、算子包清单和实际运行分支。
2. 按 [#1589 的启动配置](https://github.com/Ascend/sglang/pull/1589) 核对 Page8、分页校验、分页追加、融合 GMM1 和草稿模型设置。每次只改变计划研究的条件。
3. 固定输入和输出长度、并发、发送节奏、缓存命中及预热方式。交换基线与候选的执行顺序，分别保留每轮结果。
4. 同时报告成功数与请求总数、稳态窗口、吞吐、TPOT 和 TTFT。若研究长请求干扰，再单独报告短请求的首段输出与流式间隔，参见[成对请求实验](https://github.com/ShaqG/prefill-interference-lab/blob/main/README.zh-CN.md)。

## 4. 建议补充的回归用例

以下是后续验证建议，未计入前文的通过项。

| 输入构造 | 断言 |
| --- | --- |
| 连续把 MC2 的 5 行和 2 行请求补齐到 8 行 | 第二轮仅前 2 行参与路由，旧的 3 行不会残留，合并后返回 2 行 |
| 两个批次都含 8 个查询行，分别构造 2 行和 3 行异常分数 | 前者只重算 2 行，后者重算全部 8 行。结果与逐行稀疏参考一致 |
| 两次刷新使用不同的 scale 和 bias 数值，保持形状、类型相同 | 地址不变且数值更新。另用不同形状或类型验证显式报错 |
| 固定候选和页表，切换 Page8 与短追加相关开关 | 对照调用次数和输出，验证 Page8 命中时不执行短追加重打分 |
