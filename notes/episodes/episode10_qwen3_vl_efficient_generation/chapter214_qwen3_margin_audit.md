# Chapter 214 — 用独立样本审核作答门槛

[Episode 10](README.md) · [审核接口](../../../src/eval/continuation_margin_audit.jl) · [离线脚本](../../../scripts/mmlu_margin_audit.jl) · [中文报告](../../../scripts/mmlu_margin_audit_report.jl) · [真实权重示例](../../../examples/qwen3_continuation_margin_audit.jl)

[第 213 章](chapter213_qwen3_continuation_margin.md)中，模型在 40 道校准题上作答 8 道，答错 2 道。按作答错误率不超过 25% 的条件，选出的最小分差为 `2.346378207206726`。在另外 160 道题上，它作答 20 道，答错 12 道。如何在采用这个门槛前检查它是否可靠？

本章从这 160 题里分出 40 题，单独审核已经选定的门槛。审核时模型只答了 6 道，全部答错。剩下的 120 题留到最后，比较执行审核决定带来的变化。

| 阶段 | 总题数 | 作答 | 答对 | 答错 | 拒答 | 作答错误率 |
|---|---:|---:|---:|---:|---:|---:|
| 选门槛 | 40 | 8 | 6 | 2 | 32 | 25% |
| 独立审核 | 40 | 6 | 0 | 6 | 34 | 100% |
| 留出集，原门槛 | 120 | 14 | 8 | 6 | 106 | 42.86% |
| 同一留出集，执行审核决定 | 120 | 0 | 0 | 0 | 120 | 未定义 |

最后两行评估同一批题。审核未通过，原本会给出的 6 个错误答案和 8 个正确答案都被拦下。**全部拒答时无法计算作答错误率。** 这次实验说明门槛未通过检查，不能据此宣称模型准确率提高。

本章复用了前几章已经分析过的公开题目，适合演示分组与代码行为。要对新任务做正式评估，需要事先确定审核方案并另取未查看过的数据。

## 用自己的分数复现

在仓库根目录运行。默认读取[冻结的 Qwen3-0.6B 候选分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)，无需下载权重。各学科按题目编号除以 5 的余数分组，余 0 选门槛，余 1 审核，余 2、3、4 留出。

```sh
julia --project=. scripts/mmlu_margin_audit.jl
julia --project=. scripts/mmlu_margin_audit.jl --html > audit.html
julia --project=. scripts/mmlu_margin_audit.jl --json > audit.json
julia --project=. scripts/mmlu_margin_audit.jl --jsonl > decisions.jsonl
```

传入自己的数据时，按顺序给出三份 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 生成的 `mmlu_loglikelihood` 逐题 JSONL 文件。

```sh
julia --project=. scripts/mmlu_margin_audit.jl calibration.jsonl audit_items.jsonl test.jsonl \
    --max-risk 0.25 --confidence 0.95 --html > report.html
```

三份输入都必须非空。每题要有唯一的 `id` 和 64 位十六进制 `prompt_sha256`。脚本会检查文件内和跨文件的重复，哈希忽略大小写。它不能仅凭分数验证模型版本、哈希内容或样本独立性。请保持模型、提示词构造和评分方式一致。

| 导出选项 | 内容 |
|---|---|
| `--html` | 可离线查看的审核结论、错误率上界和留出集对照。仅含汇总数字和固定说明。 |
| `--json` | `fit` 为原门槛，`audit` 为审核结果，`baseline` 和 `evaluation` 分别统计留出集审核前后的表现。 |
| `--jsonl` | 按留出集输入顺序记录题号、标准答案、分差和前后两种决定。拒答的预测为 `null`。该文件包含标签和审核前的选择，供离线分析使用。 |

## 为什么十题全对还不够

设审核集中模型实际作答 n 题，答错 e 题。未作答的题不增加 n。在固定判定规则、样本独立同分布的前提下，给定 n，错误数服从二项分布。用单侧 Clopper–Pearson 置信上界 U 检查已作答问题的错误概率。置信水平为 c 时，若 e 小于 n，求解

```math
\sum_{j=0}^{e} {n \choose j} U^j (1-U)^{n-j} = 1-c .
```

全部答错时 U 为 1。零作答时没有上界，审核不通过。零错误且至少作答一题时，上式简化为 `U = 1 - (1-c)^(1/n)`。置信水平固定为 95% 时，10 次作答全部正确的上界约为 25.89%，11 次全部正确的上界约为 23.84%。要满足 25% 的限制，即使不答错也至少需要 11 次作答。

```julia
using LifeAI

pair(gap) = (; ranking=:sum, results=[(; token_ids=[1], logprob=0.0),
                                      (; token_ids=[2], logprob=-gap)])
fit = fit_continuation_margin(pair(2), 1; max_risk=0.25)
review = pair.(collect(3:13))
labels = ones(Int, 11)
ten = audit_continuation_margin(fit, review[1:10], labels[1:10])
eleven = audit_continuation_margin(fit, review, labels)
@assert ten.upper_risk > fit.max_risk >= eleven.upper_risk
@assert apply_continuation_margin(ten, pair(14)).reason === :audit_rejected
@assert apply_continuation_margin(eleven, pair(14)).best_index == 1
```

这个例子用两个固定大小的合成样本说明公式。正式审核应预先固定抽样计划。反复增加样本直到通过、从多个门槛中挑选审核表现最好的一个，或看过结果再降低置信水平，都会改变原有的统计解释。审核样本和未来问题的分布不同，也可能导致审核结果失效。

## 在推理中使用审核结论

`audit_continuation_margin(fit, reports, targets; confidence=0.95)` 只检查一个由 `fit_continuation_margin` 选出的门槛。它返回 `ContinuationMarginAudit`，保存原门槛、置信水平、审核题数、作答数、错误数、实测错误率、上界、状态和通过标记。只累计审核计数，不保留审核题的答案。原始报告没有题号，调用方需自行保证样本隔离。

| `status` | 条件 | 新问题的处理 |
|---|---|---|
| `:passed` | 至少一次作答且上界不超过 `fit.max_risk` | 沿用原门槛 |
| `:above_limit` | 有作答，但上界超过限制 | 拦下原本会给出的答案 |
| `:no_answers` | 有门槛，但审核集没有作答 | 拦下原本会给出的答案 |
| `:no_threshold` | 校准时没有合格门槛 | 延续全部拒答 |

把审核结果传给 `apply_continuation_margin(audit, report)` 或 `apply_continuation_margin(audit, prompts, candidates)`。未通过时，原本会作答的题返回 `best_index=nothing` 和 `:audit_rejected`，平票、分差不足或无门槛的原有原因保留。批量提示词逐条决定。继续传入原始 `fit` 会跳过审核，这仅适合对照。

用 `evaluate_continuation_margin(audit, test_reports, test_targets)` 在第三份样本上评估。标准答案缺失时传 `nothing`，一旦作答就算错误。审核和评估都要求完整报告来自相同的排序方式。作答率按全部题目计算，作答错误率只统计已经作答的问题。

## 审核错误率达标，上界仍可能超限

用同一批冻结分数和较宽松的上限，可以看到审核如何处理抽样误差。运行 `julia --project=. scripts/mmlu_margin_audit.jl --max-risk 0.8`。模型在审核集的 40 题上作答 40 道，答错 30 道。实测作答错误率为 75%，低于 80%，但 95% 单侧上界为 85.76%，因此仍然未通过。这档上限只用于说明判定差异。

一般情况下，程序通过正则化不完全贝塔函数反求上界。根据置信水平选取直接计算的尾概率，避免两次相近数相减。极小的置信水平可能使概率下溢，此时转到对数域累加二项分布的尾概率。

## 真实权重核对

[CPU 示例](../../../examples/qwen3_continuation_margin_audit.jl)用 Qwen3-0.6B 的 Float32 权重和 512 词元上下文上限重新打分。八个学科各取前三题，编号 0 用于校准，1 用于审核，2 用于留出评估，三组各 8 题。与冻结分数相比，24 题的首选项全部一致，前两名分差的最大绝对差约为 0.000073。

| 错误率上限 | 审核状态 | 审核答错 / 作答 | 留出作答数变化 |
|---:|---|---:|---:|
| 25% | 校准时无门槛 | 无作答 | 0 → 0 |
| 50% | 上界超限 | 6 / 6 | 8 → 0 |
| 100% | 通过 | 6 / 6 | 8 → 8 |

最后一档允许全部答错，仅用于检查审核通过时能否保留原决定。三个分支都对前两道留出题执行了预填充提示词的批量推理，所得下标、分差和原因与完整打分报告一致。

## 复现检查

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_margin_audit.jl)覆盖审核状态、重复候选、缺失答案、准确落在上限时的判定和批量推理。[数值测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter214_qwen3_margin_audit/stress_margin_audit.jl)用 BigFloat 直接累加二项概率，在 1,950 种样本量、置信水平和真实错误率组合上检验覆盖率，并检查百万样本及极小尾概率。[脚本测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_margin_audit.jl)检查三份输入的隔离、汇总结果和逐题决定。

最后一条命令需要把 `MODEL_DIR` 设为本地 Qwen3-0.6B 权重目录。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_continuation_margin_audit.jl
julia --project=. -O0 test/episodes/episode10*/chapter214*/stress_margin_audit.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_mmlu_margin_audit.jl
julia --project=. -O0 examples/qwen3_continuation_margin_audit.jl "$MODEL_DIR"
```
