# Chapter 207 — 候选答案的相对权重与熵

[Episode 10](README.md) · [实现](../../../src/generation/continuation_distribution.jl) · [Qwen3-0.6B 示例](../../../examples/qwen3_continuation_distribution.jl)

[第 206 章](chapter206_qwen3_prompt_batch.md)可以为多道题分别打分。这一章用同一批分数回答两个问题。模型的偏好集中在哪些选项上？调高温度后，选项的权重会怎样变化？从已有报告取得分布，无需再次调用模型。

## 从三个答案算起

假设三个单词元答案的原始概率分别是 0.01、0.04 和 0.16。第二项出现了两次，归一化时只计一次。

```julia
using LifeAI

row(id, p) = (; token_ids=[id], logprob=log(p))
rows = [row(1, 0.01), row(2, 0.04), row(2, 0.04), row(3, 0.16)]
scores = (; ranking=:sum, results=rows)

d = continuation_distribution(scores)
@assert d.indices == [1, 2, 4]
@assert d.best_index == 4
@assert d.probabilities ≈ [1, 4, 16] ./ 21
@assert d.probabilities[findfirst(==(d.best_index), d.indices)] ≈ 16/21

warm = continuation_distribution(scores; temperature=2)
@assert warm.probabilities ≈ [1, 2, 4] ./ 7
@assert warm.entropy > d.entropy
```

首选始终是原列表的第 4 项，在去重后的向量里排第 3 个。把温度从 1 调到 2，首选的相对权重从 76.19% 降到 57.14%。如果原始标签保存在向量 `labels` 中，可以用 `zip(labels[d.indices], d.probabilities)` 逐项读取标签和权重。

## 怎么读打分报告

调用 `reports = score_hf_continuations(prompts, labels)` 得到完整报告后，直接传给 `continuation_distribution(reports; temperature=1)`。一份报告返回一份分布。向量或元组返回按输入顺序排列的向量，每份报告独立归一化，可以有不同的候选和排名方式。

| 报告或参数 | 处理方式 |
|---|---|
| `ranking=:sum` | 使用整条候选的对数概率之和。温度为 1 时，权重与原始序列概率成正比。 |
| `ranking=:mean` | 使用每个词元的平均对数概率。温度为 1 时，权重与各词元条件概率的几何平均数成正比。 |
| 重复候选 | 按完整词元 ID 序列判断相等。保留首次出现的下标。所选分数冲突时报错。 |
| 并列第一 | `best_index` 取最早出现的选项。如果需要并列时拒答，可用[分差决策](chapter203_qwen3_continuation_decisions.md)。 |
| 仅一个不同答案 | 权重为 1，熵为 0。 |
| 前 K 名或决策报告 | 拒绝带 `indices` 的报告。省略的选项会改变分母，排名顺序也无法直接充当原始顺序。 |

温度转换为 Float64 后必须有限且大于零，所选分数也须能转换为有限的 Float64。每批最多 1,000,000 份报告。每份报告沿用打分接口的 1,000,000 个候选词元上限，包含重复项。

## Qwen3-0.6B 实测

[示例](../../../examples/qwen3_continuation_distribution.jl)使用 Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca` 的 Float32 权重，静态缓存，窗口长度为 256。提示词关闭思考模式，要求只输出城市名并加句号。候选列表为 `["北京。", "东京。", "东京。", "巴黎。"]`，按总分排名。两档温度共用一次完整打分的结果。

| 问题 | 首选（原下标） | 温度 1 的首选权重 | 温度 2 的首选权重 | 温度 1 的熵 | 温度 2 的熵 |
|---|---|---:|---:|---:|---:|
| 法国首都 | 巴黎（4） | 99.8705% | 96.4593% | 0.00991 | 0.15640 |
| 日本首都 | 东京（2） | 99.9483% | 97.4448% | 0.00450 | 0.12949 |
| 中国首都 | 北京（1） | 99.9988% | 99.5366% | 0.00015 | 0.03253 |
| 意大利首都 | 北京（1） | 53.9948% | 50.0749% | 0.70912 | 0.82915 |

温度升高后，四组分布都更分散。第四题有意漏掉了正确答案。温度为 1 时，“北京”得到 53.99% 的权重，“巴黎”得到 45.68%。在列表末尾补回“罗马。”并对意大利题重新打分，原有四行的逐词元分数、总分和均值都没变。“罗马”以 99.9527% 的权重成为首选，“北京”降到 0.0255%，整组的熵降到 0.00443 nat。

权重只描述模型在给定选项之间的偏好，不能解释为答对的概率。即使采用总分，候选也可能相互重叠。例如同时列出词元序列 `[a]` 和 `[a, b]` 时，生成后者必然也生成了前者，两个事件并不互斥。

## 数值稳定性和内存

对去重后的分数 $s_i$ 取最大值 $m$。先计算 $a_i=(s_i-m)/T$，再计算 $p_i=\exp(a_i)/\sum_j\exp(a_j)$。对数权重直接由 $a_i$ 减去对数归一化常数得到。保留一份最大项的单位权重，用 `log1p` 处理其余权重之和。分差为 1,000、温度为 1 时，较小的权重可能已下溢为零，对数权重仍可保留为 −1,000。

返回的 `entropy` 是以自然对数计算的香农熵，单位为 nat。计算时跳过零权重，避免极端温度下出现 `0 * -Inf`。有 K 个不同选项时，均匀分布的熵最大，为 `log(K)`。

模型的对数概率不会大于零。手工构造的报告可能包含正负两种极端分数。压力测试发现，令 `M = floatmax(Float64)`，分数为 `[-M/2, M]`，温度为 1.5。直接相减会溢出，先分别除以温度也会因为两次舍入而得到负无穷。现在只在差值溢出时使用局部的 256 位 BigFloat 重新计算。这组输入得到的对数权重为 `[-M, 0]`，调用者设置的精度保持不变。

用词元序列作字典键，只为每条不同序列追加一次下标和分数。以 16 种单词元答案为例，Julia 1.12.6 在预热后处理 16 行和 65,536 行时，单次调用均分配了 2,784 字节。测量只覆盖 `continuation_distribution` 调用，输入报告已准备好。每一行仍需验证，处理时间会随行数增加。

## 复现

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_distribution.jl)覆盖手算样例、混合报告、无效参数、动态与静态缓存。[独立压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter207_qwen3_continuation_distribution/stress_continuation_distribution.jl)用 1,152 位 BigFloat 对照极端分数和随机批次，并限制重复项的额外分配。

Julia 1.12.6 的 CPU 验证通过了本章 134 项接口检查和 472 项压力检查。真实权重实验使用 Qwen3-0.6B，未覆盖 GPU 或 Qwen3-VL-2B。

在仓库根目录运行。最后一条命令需要本地 Qwen3-0.6B 权重。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 -t2 test/episodes/episode02*/chapter09*/test_continuation_distribution.jl
julia --project=. test/episodes/episode10*/chapter207*/stress_continuation_distribution.jl
julia --project=. -O0 examples/qwen3_continuation_distribution.jl "$MODEL_DIR"
```
