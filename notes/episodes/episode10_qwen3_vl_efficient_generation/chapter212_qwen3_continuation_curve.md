# Chapter 212 — 覆盖率与候选数量的取舍

[Episode 10](README.md) · [曲线接口](../../../src/eval/continuation_curve.jl) · [MMLU 脚本](../../../scripts/mmlu_coverage_curve.jl) · [中文报告](../../../scripts/mmlu_coverage_report.jl) · [真实权重示例](../../../examples/qwen3_continuation_curve.jl)

在四选一题中，永远保留四个选项就能确保正确答案留在集合里。要判断模型能否帮人缩小范围，还得问另一件事。换一组校准题后，模型能否仍然保留正确答案，同时排除至少一个选项？

[第 211 章](chapter211_qwen3_continuation_splits.md)固定了一个目标覆盖率，轮换校准组。本章固定每道题的分数和组号，同时比较多个目标。在 200 道题上，目标从 80% 提高到 90% 后，每轮都保留正确答案的题数从 151 增至 178，但每轮都能保留正确答案且排除选项的题数从 80 降至 40。

## 离线生成报告

在仓库根目录运行。默认使用[第 37 章的 Qwen3-0.6B 参考分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)，无需下载权重。

```sh
julia --project=. scripts/mmlu_coverage_curve.jl
julia --project=. scripts/mmlu_coverage_curve.jl --html > coverage.html
julia --project=. scripts/mmlu_coverage_curve.jl --csv > coverage.csv
```

HTML 报告将全部题目按结果分成五类。展开一行可查看各类题数、未达标组数、空集和集合大小变化的情况。文件仅包含汇总数字及说明，离线可读。CSV 的每一行对应一个目标。

也可以传入 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 按 `mmlu_loglikelihood` 协议保存的逐题文件。脚本按题目 ID 最后一段的非负十进制编号取余分组。每组至少有一题。重复 ID、跨组重复提示词哈希和缺组会被拒绝。没有 `prompt_sha256` 时无法发现换了 ID 的重复提示词。

```sh
julia --project=. scripts/mmlu_coverage_curve.jl items.jsonl \
  --groups 5 --temperature 1 --coverages 0.9,0.5,0.8 --html > comparison.html
```

## 七个目标，五组校准题

每个学科 25 道题，按编号除以 5 的余数分组。每轮选一组 40 题校准，另外 160 题评估，温度固定为 1。每题只统计自己没有参与校准的四轮。命中表示正确答案被保留，无论它是否排第一。

| 目标 | 各组实测覆盖率 | 低于目标的组数 | 平均排除项数 | 每轮均命中 | 每轮均命中且排除选项 | 每轮全选 |
|---:|---:|---:|---:|---:|---:|---:|
| 25% | 18.75% – 38.75% | 2 | 3.2675 | 42 | 42 | 0 |
| 50% | 41.875% – 61.875% | 2 | 2.2450 | 88 | 85 | 0 |
| 75% | 68.75% – 85% | 3 | 1.2550 | 141 | 85 | 24 |
| 80% | 73.75% – 86.25% | 2 | 1.0575 | 151 | 80 | 39 |
| 90% | 86.875% – 94.375% | 1 | 0.4800 | 178 | 40 | 104 |
| 95% | 88.75% – 98.125% | 1 | 0.2725 | 182 | 22 | 135 |
| 99% | 100% – 100% | 0 | 0 | 200 | 0 | 200 |

以 90% 这一行为例，178 道每轮都命中的题可以再分为三类。40 道每轮都排除了选项，104 道每轮都全选，另外 34 道有时全选。其余 22 道题中，9 道命中状态随分组变化，13 道从未命中。五类相加正好是 200 道题。

平均排除数也包括误删的正确答案。目标为 25% 时，平均每轮排除超过三项，甚至有 15 道题每轮都是空集。只看排除数同样会高估效果。

## 在 Julia 中比较指定目标

下面三道题的正确答案都是第一项。每题单独成组，另两题分两轮为它提供阈值。50% 和 25% 共用相同阈值。90% 超出了单题校准能提供有限阈值的范围。

```julia
using LifeAI

pair(p) = (; ranking=:sum, results=[(; token_ids=[1], logprob=log(p)),
                                    (; token_ids=[2], logprob=log1p(-p))])
reports = pair.([0.9, 0.6, 0.3])
curve = evaluate_continuation_curve(reports, [1, 1, 1], [0, 1, 2];
                                    coverages=(0.9, 0.5, 0.25))
wide, half, quarter = curve.points
@assert wide.always_keep_all == 3 && wide.mean_excluded == 0
@assert half.mean_size == quarter.mean_size == 5/6
@assert half.always_narrow_hit == 1 && half.never_hit == 1
```

传入完整的候选打分报告、从 1 开始的正确答案下标和组号。每题都要参与校准，正确答案必须在初始候选中。所有报告使用相同的 `:sum` 或 `:mean` 排序。词元相同的候选只计一次。组号为非负整数，至少两组。目标向量或元组非空，转为 Float64 后每一项都须大于 0、至多为 1 且互不重复。

`curve.points` 按请求顺序返回。顶层还记录题数 `count`、组数 `group_count`、温度 `temperature` 和排序 `ranking`。

| 每个点的字段 | 统计口径 |
|---|---|
| `target`、`min_coverage`、`max_coverage`、`below_target_groups` | 目标、各组实测覆盖率的上下界及严格低于目标的组数。等于目标算达标。 |
| `always_hit`、`never_hit`、`hit_changed` | 每轮命中、从未命中及部分轮次命中的题数。 |
| `size_changed`、`always_keep_all`、`always_empty` | 集合大小出现变化、每轮保留全部不同候选、每轮得到空集的题数。 |
| `always_narrow_hit` | 每轮都保留正确答案且每轮都排除至少一项的题数。仅有一个不同候选的题无法满足。 |
| `min_mean_size`、`max_mean_size` | 各组每题平均保留项数的上下界。 |
| `mean_size`、`mean_excluded` | 按全部留出评估次数计算的平均保留和排除项数。即使组大小不等，每题也有相同权重。 |

## 相同阈值可以复用哪些结果

沿用[第 210 章](chapter210_qwen3_continuation_sets.md)的分割共形预测规则。校准题数为 n 时，选择满足 `k / (n + 1) ≥ target` 的最小整数 k。阈值由正确答案的第 k 小负对数似然决定。相邻目标可能对应相同的秩，也可能跨过多个分数并列的秩，集合仍保持不变。

曲线接口对每题只归一化和排序一次。按从小到大的目标依次计算，找到每组当前阈值对应的最后一个并列秩。所有组都不需要改变阈值的最远目标，取各组上界的最小值。在这个区间中复用集合统计，并将各组实测覆盖率重新与目标比较，最后恢复请求顺序。

例如，每组校准 40 题时，目标 54%、55%、56% 都取第 23 小的分数。三档结果的平均保留项数都是 1.97375，但低于目标的组数分别为 1、2、3。若连未达标组数也直接复用，就会漏掉这种差异。

```sh
julia --project=. scripts/mmlu_coverage_curve.jl --coverages 0.54,0.55,0.56
```

按 1 个百分点的步长扫描 1% 到 100%，54% 到 60% 的七档都有 98 道题每轮命中且排除了选项，在这次扫描中并列最多。这个指标没有体现漏掉正确答案的代价。评估组之间有重叠，不同目标也反复使用同一批题。如果据此选择目标，需另用未参与选择的测试集检验，不能将同一批结果当作部署保证。

## 一次计算多个目标的成本

[CPU 基准](../../../benchmarks/continuation_curve.jl)从上述 200 题的打分报告开始计时，固定五组、温度 1，不含模型推理。逐档调用每次只传一个目标，合并调用一次传入所有目标。两种方式预热后交替先后顺序测量九轮，每轮核对每个目标的全部 15 个字段。下表取耗时与累计分配字节数各自的中位数。

| 目标 | 逐档耗时 | 合并耗时 | 逐档分配字节 | 合并分配字节 |
|---|---:|---:|---:|---:|
| 默认 7 档 | 3.811 ms | 1.806 ms | 1,672,944 | 511,360 |
| 100 档，步长 1 个百分点 | 52.462 ms | 8.527 ms | 24,102,424 | 2,153,128 |
| 500 档，步长 0.2 个百分点 | 379.184 ms | 9.404 ms | 120,452,240 | 2,271,480 |

五组各有 40 道校准题，因此即使请求 500 档，整组阈值最多也只有 41 种组合。合并计算这 500 档时，累计分配量减少约 98.1%。这次使用 Julia 1.12.6、Zen 4 和 `-O0`，同时还有真实权重推理在运行。耗时随机器负载和组大小而变，组大小差异大时可复用的结果也会减少。

## 真实权重核对

[CPU 示例](../../../examples/qwen3_continuation_curve.jl)用 Qwen3-0.6B 的 Float32 权重和 512 词元的上下文上限重新打分。从八个学科各取编号 0、1、2 的三道题，按编号分三组，每轮用 8 题校准、16 题评估。24 题的首选项和提示词长度均与参考文件一致，96 个候选对数概率与参考值的最大绝对差约为 0.000089。

目标 80% 和 85% 都取第 8 小的分数。三组实测覆盖率在 87.5% 到 100% 之间，22 题每轮均命中，其中只有 3 题每轮都能排除选项。目标升到 90% 或 95% 时需要第 9 小的分数，超过了 8 题校准集的大小。此时阈值为正无穷，24 题都保留了四个选项，覆盖率达到 100% 并不代表模型选对了更多题。

## 复现检查

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_curve.jl)有 58 项，[压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter212_qwen3_continuation_curve/stress_continuation_curve.jl)有 136 项，[脚本测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_coverage_curve.jl)有 45 项。压力测试中有一例将 8,192 题分成 4,096 组，16,387 个目标只对应两种阈值组合。

在仓库根目录运行。只有最后一条命令需要将 `MODEL_DIR` 设为本地 Qwen3-0.6B 权重目录。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_continuation_curve.jl
julia --project=. -O0 test/episodes/episode10*/chapter212*/stress_continuation_curve.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_mmlu_coverage_curve.jl
julia --project=. -O0 benchmarks/continuation_curve.jl
julia --project=. -O0 examples/qwen3_continuation_curve.jl "$MODEL_DIR"
```
