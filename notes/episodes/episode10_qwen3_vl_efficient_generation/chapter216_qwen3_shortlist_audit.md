# Chapter 216 — 候选提示会漏掉正确答案吗

[Episode 10](README.md) · [审核接口](../../../src/eval/continuation_shortlist_audit.jl) · [离线脚本](../../../scripts/mmlu_shortlist_audit.jl) · [中文报告](../../../scripts/mmlu_shortlist_audit_report.jl) · [CPU 示例](../../../examples/qwen3_shortlist_audit.jl)

[第 215 章](chapter215_qwen3_continuation_triage.md)的模型在拒答后，有时能把四个选项缩小到两个或三个。一旦提示漏掉了正确答案，照着提示排除选项的人就会犯错。要决定能否展示提示，需要单独审核**实际会展示的候选**。

本章把允许的遗漏率设为 10%，用独立题组计算 95% 单侧置信上界。在 40 道审核题中，模型原本会给出 13 份候选，其中 1 份漏掉了正确答案。观测遗漏率为 7.69%，但上界为 **31.63%**，证据不足以通过审核。

在最后 40 道留出题上，审核隐藏了 14 份提示，其中 12 份保留了正确答案，2 份漏掉了它。自动作答仍为 0，全部 40 题都交给人工。隐藏提示同时失去了可能有用的信息，这项实验没有测量人工答题的准确率或用时。

## 五组题各有一个用途

默认使用[第 37 章的 Qwen3-0.6B 参考分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)。每个学科各有 25 道题，按题目编号除以 5 的余数分组。每组覆盖八个学科，每科五道题。

| 余数 | 用途 | 默认结果 |
|---|---|---|
| 0 | 选作答分差门槛 | 在样本作答错误率上限 25% 下，门槛约为 2.3464 |
| 1 | [独立审核自动作答](chapter214_qwen3_margin_audit.md) | 6 次作答全部错误，停用自动作答 |
| 2 | 用拒答题校准候选集合 | 40 题全部参与，目标覆盖率 90%，温度 1 |
| 3 | 审核会展示的候选 | 13 份候选漏掉 1 次，未通过 |
| 4 | 用固定规则比较审核前后 | 提供候选从 14 题变为 0 题，无提示复核从 26 题变为 40 题 |

上一章的 80 道留出题现在分成了最后两组。第 3 组原本有 12 / 13 份提示命中，第 4 组有 12 / 14 份命中，合起来正好是上一章的 24 / 27。第 4 组的标签只用于最终评估。这些题在前几章已经分析过，适合复现方法。正式部署前应固定模型与规则并收集新的独立数据。

## 为什么一次遗漏就没通过

令 n 为会展示的候选份数，m 为其中漏掉正确答案的次数。使用与作答审核相同的单侧 Clopper–Pearson 上界。只有 n 大于零且上界小于或等于预设限制时才通过。自动作答和无提示复核都不计入 n。若正确选项本来就不存在，展示提示仍计一次遗漏。

- `passed` 表示通过，沿用原有提示规则。
- `above_limit` 表示上界超过限制，隐藏所有原本会展示的提示。
- `no_shortlists` 表示没有可供审核的提示，遗漏率和上界均未定义。之后即使遇到可缩小范围的题，也不展示提示。

在 95% 单侧置信水平、10% 遗漏率限制下，若没有遗漏，上界是 `1 - 0.05^(1/n)`。28 份全对时上界约 10.15%，29 份全对时降到 9.81%。如果有 1 次遗漏，至少要有 46 份候选才可能通过。这里的样本量按提示份数计算。因此，即使 40 道审核题都能给出候选，只要有 1 次遗漏就无法通过。

这些数字用于事前规划固定样本量。审核要求题目独立同分布，且模型、门槛、温度、展示规则、风险限制和置信水平均事先固定。反复增加样本直到通过、根据审核结果改限制，或在分布变化后沿用原结论，都会失去原有统计依据。自动作答与候选审核分别估计各自的条件风险，两个 95% 水平不能直接解释成 95% 的联合保证。

## 轮换题组

从第 k 组开始按顺序分配五项用途，组号到 4 后回到 0。各轮的留出题互不重复，但同一道题在其他轮中会参与校准或审核。五轮用来观察题组变化的影响，不能当作五次独立实验。

| 起始组 k | 审核遗漏 / 展示 | 遗漏率上界 | 留出组原本命中 / 展示 | 审核后展示 |
|---:|---:|---:|---:|---:|
| 0 | 1 / 13 | 31.63% | 12 / 14 | 0 |
| 1 | 2 / 19 | 29.58% | 15 / 21 | 0 |
| 2 | 4 / 15 | 51.08% | 11 / 14 | 0 |
| 3 | 3 / 10 | 60.66% | 6 / 8 | 0 |
| 4 | 3 / 10 | 60.66% | 12 / 13 | 0 |

五轮中有资格参与审核的提示最多只有 19 份。即使这一轮没有遗漏，按上述限制也无法通过。这个设计能展示小样本下的行为，不能确定扩大审核集后能否通过。

## 离线使用

在仓库根目录运行，无需模型权重。

```sh
julia --project=. scripts/mmlu_shortlist_audit.jl
julia --project=. scripts/mmlu_shortlist_audit.jl --html > audit.html
julia --project=. scripts/mmlu_shortlist_audit.jl --json > summary.json
julia --project=. scripts/mmlu_shortlist_audit.jl --jsonl > decisions.jsonl
```

自备数据时，依次传入五份 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 的 `mmlu_loglikelihood` 逐题记录。每份都须非空，题号和 `prompt_sha256` 在文件内和跨文件都不能重复。脚本无法从分数确认模型版本或样本独立性。

```sh
julia --project=. scripts/mmlu_shortlist_audit.jl margin.jsonl answers.jsonl sets.jsonl hints.jsonl test.jsonl \
    --max-risk 0.25 --confidence 0.95 --coverage 0.9 --temperature 1 \
    --max-miss 0.1 --shortlist-confidence 0.95 --html > audit.html
```

`--confidence` 只用于自动作答审核，`--shortlist-confidence` 只用于候选审核。`--coverage` 控制展示筛选前的集合，`--max-miss` 控制筛选后遗漏率的上界。

JSON 中的 `audit` 和 `shortlist_audit` 分别给出两次审核结果，`before` 和 `evaluation` 在同一组留出题上比较提示审核前后。未定义的比率写为 `null`。HTML 只包含汇总信息。JSONL 仅输出最终决定。下面这道题的提示已被隐藏，文件中不含被隐藏的选项、分数或标准答案。

```json
{"id":"mmlu/abstract_algebra/14","action":"review","reason":"shortlist_rejected","choices":[]}
```

## 在 Julia 中调用

以下合成数据用重复报告演示分母和审核边界。使用真实报告时，五个阶段应分别使用独立样本。

```julia
using LifeAI

report(xs...) = (; ranking=:sum,
    results=[(; token_ids=[i], logprob=x) for (i, x) in enumerate(xs)])
fit = fit_continuation_margin(report(-2, 0), 2)
answers = audit_continuation_margin(fit, fill(report(-3, 0), 12), fill(2, 12))
policy = fit_continuation_triage(answers, report(-7, -1, -7, 0), 2; coverage=0.5)

hint = report(-8, -1, -8, 0)
audit = audit_continuation_shortlists(policy, fill(hint, 13), [fill(2, 12); 1])
@assert audit.status == :above_limit && audit.misses == 1

held = [report(-4, -4, -4, 0), hint, report(-9, -1.5, -9, 0)]
@assert apply_continuation_triage(policy, held)[2].indices == [2, 4]
final = apply_continuation_triage(audit, held)
@assert final[1].action == :answer
@assert final[2] == (; action=:review, reason=:shortlist_rejected, indices=Int[])
q = evaluate_continuation_triage(audit, held, [4, 2, 4])
@assert q.answered == 1 && q.shortlisted == 0 && q.reviewed == 2
```

传入 `audit` 才启用候选审核。传入 `policy` 仍可用于离线对照。两者都支持单条或批量打分报告，也可以用 `apply_continuation_triage(audit, prompts, candidates)` 对已预填充的提示词推理。已接受的自动作答和原本就没有提示的复核题均保持原样。

## 真实权重核对

CPU 示例使用 Qwen3-0.6B Float32 权重，对八个学科各取前五题，按题目编号分成五组，每组八题。两种设置都沿用同一条自动作答规则。

| 校准目标 | 审核组遗漏 / 展示 | 审核状态 | 留出组原本命中 / 展示 | 审核后无提示复核 |
|---:|---:|---|---:|---:|
| 75% | 1 / 4 | `above_limit` | 1 / 2 | 8 |
| 90% | 无展示 | `no_shortlists` | 无展示 | 8 |

75% 一档的遗漏率上界为 75.14%。90% 一档的八道校准题需要取第九个次序统计量，阈值按约定为正无穷，因此全选，无法给出缩小范围的提示。

本次复算的 40 道题首选项全部与参考结果一致，候选对数概率的最大绝对差约为 `8.89e-5`。在两档覆盖率下，另对留出组的前两题做批量预填充推理，审核后的决定与使用完整打分报告得到的结果一致。

## 复现检查

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_shortlist_audit.jl)覆盖重复候选、缺失答案、单题和批量推理。[脚本测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_shortlist_audit.jl)检查五组隔离、轮换、输出字段和无提示分支。[压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter216_qwen3_shortlist_audit/stress_shortlist_audit.jl)直接求和二项概率，核对审核是否通过和置信上界。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_continuation_shortlist_audit.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_mmlu_shortlist_audit.jl
julia --project=. -O0 test/episodes/episode10*/chapter216*/stress_shortlist_audit.jl

# 仅此命令需要将 MODEL_DIR 指向本地模型目录
julia --project=. -O0 examples/qwen3_shortlist_audit.jl "$MODEL_DIR"
```
