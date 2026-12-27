# Chapter 210 — 候选答案的预测集合

[Episode 10](README.md) · [校准与预测](../../../src/eval/continuation_sets.jl) · [评估](../../../src/eval/continuation_set_quality.jl) · [离线脚本](../../../scripts/predict_mmlu_sets.jl) · [真实权重示例](../../../examples/qwen3_continuation_sets.jl)

四选一题如果总是保留四个选项，正确答案的覆盖率自然能达到 100%，却没有排除任何选项。本章用分割共形预测（split conformal prediction）决定每题保留哪些候选，再检查每题平均需要保留几个选项。

## 从三道校准题算出门槛

先固定模型、候选生成规则、排序方式和温度。下面三道校准题都是二选一，正确答案均为第一项，模型给它的相对权重分别是 0.9、0.8、0.6。目标覆盖率是 50%，按规则取第二小的负对数似然（NLL），即 `-log(0.8)`。新题的每个候选都单独与这个门槛比较，权重至少为 0.8 的才保留。

```julia
using LifeAI

pair(p) = (; ranking=:sum, results=[(; token_ids=[1], logprob=log(p)),
                                    (; token_ids=[2], logprob=log1p(-p))])
fit = fit_continuation_set(pair.([0.9, 0.8, 0.6]), [1, 1, 1]; coverage=0.5)
@assert fit.rank == 2 && fit.threshold ≈ -log(0.8)

reports = pair.([0.85, 0.5, 0.1])
sets = continuation_prediction_set(fit, reports)
@assert [s.indices for s in sets] == [[1], Int[], [2]]
@assert only(sets[1].probabilities) ≈ 0.85
q = evaluate_continuation_sets(fit, reports, [1, 2, 1])
@assert q.hits == 1 && q.coverage == 1/3 && q.mean_size == 2/3
@assert q.empty_count == 1 && q.singleton_accuracy == 0.5
```

第一题只保留了正确选项。第二题两项都低于门槛，得到空集。第三题只保留了错误选项。两次单选中只有一次命中。使用时可以把空集和多选交给后续核查，单选的可靠性也需要单独验证。

## 如何确定阈值

给定 `n` 道校准题和目标覆盖率 `c`，取满足 `k / (n + 1) ≥ c` 的最小整数 `k`。将每道题正确选项的 NLL 从小到大排列，取第 `k` 项作为阈值。如果 `k = n + 1`，阈值为正无穷，所有不同候选都会保留。实现用 Float64 比较比例，避免 `3 * nextfloat(2/3)` 舍入为 2 时把第 3 项误选成第 2 项。

当校准题和新题可交换、每题都有正确选项时，新题正确选项在这 `n + 1` 个分数中的位置具有对称性。没有并列时，落在前 `k` 位的概率是 `k / (n + 1)`。阈值上的并列项全都保留，命中概率可以更高。这给出了新题的边际覆盖率下界。某个固定评估集、某一学科或只保留一个选项的题目都可能低于目标。

模型分数来自 [`score_hf_continuations`](chapter199_qwen3_continuation_scoring.md) 的完整报告。候选权重沿用[第 207 章](chapter207_qwen3_continuation_distribution.md)的计算。给定的选项决定了归一化分母，不能先筛前 K 名再计算。阈值比较直接使用对数权重，两个都舍入到 0 的概率仍可能落在阈值两侧。

| 接口 | 行为 |
|---|---|
| `fit_continuation_set(reports, targets; coverage=0.9, temperature=1)` | 传入一份报告和一个标准答案下标，或两组等长数据。校准题的正确答案必须存在。所有报告使用相同的 `:sum` 或 `:mean` 排序。 |
| `continuation_prediction_set(fit, reports)` | 按原输入顺序返回 `indices` 和对应的 `probabilities`，保留它们在完整分布中的权重。只有恰好保留一个候选时才给出 `singleton_index`。 |
| `evaluate_continuation_sets(fit, reports, targets)` | 记录每题的集合、`target_index` 和 `hit`，汇总命中率、平均集合大小、空集数和单例数。没有单例时 `singleton_accuracy` 为 `nothing`。 |

所有下标从 1 开始。词元序列相同的候选只算一次，标注在重复项上的答案映射到首次出现的下标。评估时若正确答案缺席，可用 `nothing` 表示，按未命中计入总题数。[第 208 章](chapter208_qwen3_continuation_quality.md)的 `coverage` 衡量初始候选里有没有正确答案，本章衡量筛选后还保留正确答案的题目比例。

## 在 160 道题上比较集合大小

```sh
julia --project=. scripts/predict_mmlu_sets.jl
julia --project=. scripts/predict_mmlu_sets.jl --coverage 0.5
julia --project=. scripts/predict_mmlu_sets.jl --jsonl > sets.jsonl
```

不传文件时，使用[第 37 章保存的 Qwen3-0.6B 分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)。每个学科用编号 0、5、10、15、20 的题校准，另外 20 题用于评估，共 40 题校准、160 题评估。温度固定为 1。下表最右列从左至右依次列出保留 0、1、2、3、4 个选项的题数。

| 目标覆盖率 | k | 保留正确答案 | 实测覆盖率 | 平均选项数 | 各集合大小的题数 |
|---:|---:|---:|---:|---:|---|
| 25% | 11 | 41/160 | 25.625% | 0.68125 | 51、109、0、0、0 |
| 50% | 21 | 88/160 | 55% | 1.86875 | 0、54、73、33、0 |
| 80% | 33 | 138/160 | 86.25% | 3.175 | 0、9、24、57、70 |
| 90% | 37 | 151/160 | 94.375% | 3.6625 | 0、2、9、30、119 |
| 99% | 41 | 160/160 | 100% | 4 | 0、0、0、0、160 |

目标为 90% 时，**119 道题没有排除任何选项**。只剩一个选项的两道题都答对了，但样本太少，不能据此推断单选准确率接近 100%。目标改为 50% 后，54 道题只留下一个选项，其中 21 道答对。同一个模型在这批题上的首选准确率始终是 52/160。数据来自已查看过的固定分组，用于演示不同目标的代价。

## 复用自己的逐题结果

```sh
julia --project=. scripts/predict_mmlu_sets.jl calibration.jsonl evaluation.jsonl \
  --coverage 0.9 --temperature 1 --jsonl > sets.jsonl
```

输入文件来自 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 的 `mmlu_loglikelihood` 协议。首份文件用于校准，第二份用于评估。脚本检查跨文件的重复 ID。如果两份记录都带 `prompt_sha256`，也会拒绝 ID 不同但提示相同的题。文件缺少哈希时，这类重复可能遗漏。若需要[选择温度](chapter209_qwen3_continuation_calibration.md)，请另备第三组题调温，在读入校准集前固定温度。

默认输出汇总。加上 `--jsonl` 后，按评估文件顺序每题输出一行，保留原始 `id`、候选字母 `choices`、对应权重 `probabilities`、单选结果 `singleton`、标准答案 `expected` 和命中标记 `hit`。空集和多选的 `singleton` 都是 `null`。

## 用真实权重检查小样本边界

[CPU 示例](../../../examples/qwen3_continuation_sets.jl)加载 Qwen3-0.6B Float32，修订版为 `c1899de289a04d12100db370d81485cdf75e47ca`，上下文窗口为 512。每个学科取 0 号题校准、1 号题评估。重新计算这 16 道题的 64 个选项分数，与 Transformers 参考值的最大绝对差约为 `8.89e-5`。每题只打一次分，以下三档预测的 24 个集合与参考分数推导的集合逐项相同。

| 目标覆盖率 | k | NLL 阈值 | 保留正确答案 | 平均选项数 | 只保留一项的题数 |
|---:|---:|---:|---:|---:|---:|
| 50% | 5 | 1.797183 | 3/8 | 1.875 | 4 |
| 80% | 8 | 5.068488 | 8/8 | 3.75 | 0 |
| 90% | 9 | 正无穷 | 8/8 | 4 | 0 |

模型在这 8 道评估题上的首选全部错误。目标为 50% 时，4 道只保留一项的题也全部答错。目标为 90% 时，8 道校准题不足以给出有限的阈值，任何四选一模型都会保留所有选项。

## 复现检查

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_sets.jl)的 150 项检查覆盖阈值、重复答案、偏移下标、空集和解码次数。[压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter210_qwen3_continuation_sets/stress_continuation_sets.jl)的 54 项检查包含逐题留一、高精度对照和权重下溢。[脚本测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_prediction_sets.jl)的 32 项检查覆盖冻结分数、文件重叠与逐题输出。三组检查在 Julia 1.12.6 的 CPU 环境下通过。默认导出的 160 行也用 Python 的 70 位十进制精度独立核对，586 个权重的最大绝对差约为 `1.11e-16`。

前三条 Julia 命令只需仓库内的数据。最后一条需要在 `MODEL_DIR` 指定本地 Qwen3-0.6B 权重目录。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_continuation_sets.jl
julia --project=. -O0 test/episodes/episode10*/chapter210*/stress_continuation_sets.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_mmlu_prediction_sets.jl
julia --project=. -O0 examples/qwen3_continuation_sets.jl "$MODEL_DIR"
```
