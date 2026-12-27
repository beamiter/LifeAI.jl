# Chapter 215 — 拒答后能否帮人缩小选择范围

[Episode 10](README.md) · [推理与评估](../../../src/eval/continuation_triage.jl) · [离线脚本](../../../scripts/mmlu_triage.jl) · [中文报告](../../../scripts/mmlu_triage_report.jl) · [CPU 示例](../../../examples/qwen3_continuation_triage.jl)

[第 214 章](chapter214_qwen3_margin_audit.md)的作答门槛没有通过独立审核。模型不能直接给出答案，但有时仍能帮人排除一两个选项。本章保留自动作答的审核条件，再用[第 210 章的预测集合](chapter210_qwen3_continuation_sets.md)给人工复核提供提示。

在 80 道 MMLU 留出题上，**没有一道题自动作答，全部仍需人工判断**。其中 27 道题可以缩小到两个或三个选项，24 道保留了正确答案。其余 53 道不提供提示。这个结果也说明提示可能误导人，不能把被排除的选项当成必然错误。

| 系统返回 | 题数 | 如何使用 |
|---|---:|---|
| `answer` | 0 | 审核通过且分差达标，给出一个答案 |
| `shortlist` | 27 | 提供按原题顺序排列的选项，6 题剩两项，21 题剩三项 |
| `review` | 53 | 人工查看原题和全部选项，不给出候选提示 |

## 四组题分开使用

默认读取[第 37 章的 Qwen3-0.6B 分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)。八个学科各 25 道题，每个学科都按题目编号除以 5 的余数分组。

| 余数 | 题数 | 用途 |
|---|---:|---|
| 0 | 40 | 在作答错误率不超过 25% 的限制下选出分差门槛 |
| 1 | 40 | 用 95% 单侧置信上界审核固定门槛。模型作答 6 题，全部答错，审核未通过 |
| 2 | 40 | 将审核规则应用到新题。只用未自动作答的题校准候选集合，本次共 40 题 |
| 3、4 | 80 | 对最终规则做一次留出评估 |

前两步与第 214 章相同。原先 120 道留出题中的 40 道现在用于候选集合校准，两章最终评估的分母不同。这里复用了此前已分析的题目，适合复现流程。正式评估应提前固定模型、候选构造、温度和各项限制，另取未使用过的样本。

## 如何决定展示哪些候选

首先按词元序列去重，重复项只保留第一次出现的下标。只有审核后的作答规则接受一道题时，才给出单个答案。其余题使用独立校准的阈值筛选候选。集合至少有两个不同选项且排除了至少一项，才会展示。候选按原始顺序返回，不显示模型分数或首选项。

- 空集或只剩一个选项时不展示，避免把拒答变成单项提示。
- 全部保留时无法缩小范围，也不展示。
- 如果原题只有两个不同选项，拒答后无论集合大小都交给人工，不展示提示。
- 如果第三组全被自动作答，就没有可校准的拒答题。以后遇到拒答时直接交给人工。

### 90% 的目标为什么只命中了 24 / 27

目标覆盖率 90%、温度 1 时，40 道校准题取第 37 小的正确答案负对数概率，阈值约为 4.626244。留出集的原始预测集合在 80 道题里保留了 75 道题的正确答案。50 道题保留全部选项，3 道题只保留一个选项。去掉这 53 道后，实际展示的 27 份候选中有 24 份保留了正确答案，实测覆盖率为 88.89%。

在拒答规则固定、正确答案存在且该组样本可交换的条件下，分割共形预测的边际覆盖结论适用于**全部拒答题筛选展示前的预测集合**。按集合大小筛选后，展示的候选没有同样的覆盖保证。

| 目标覆盖率 | 原始集合命中 / 80 | 展示候选 | 其中命中 | 无提示复核 |
|---:|---:|---:|---:|---:|
| 50% | 38 | 35 | 19 | 45 |
| 75% | 55 | 60 | 40 | 20 |
| 80% | 61 | 57 | 42 | 23 |
| 85% | 68 | 47 | 39 | 33 |
| 90% | 75 | 27 | 24 | 53 |
| 95% | 79 | 11 | 10 | 69 |
| 99% | 80 | 0 | 0 | 80 |

不同目标复用同一批题。若用这张表选择目标，需要另外的测试集检验。99% 时阈值为正无穷，全选不产生候选提示，展示后的覆盖率未定义。

## 换一批题，提示还可靠吗

固定默认参数，将五组题的用途轮换。每轮从第 k 组开始，依次用三组题选门槛、审核门槛、校准候选集合，剩下两组留出。组号到 4 后回到 0。五轮中没有一轮通过作答审核，每轮 80 题均需人工判断。

| 起始组 k | 留出组 | 原始集合命中 / 80 | 提示命中 / 展示 | 提示命中率 | 无提示复核 |
|---:|---|---:|---:|---:|---:|
| 0 | 3、4 | 75 | 24 / 27 | 88.9% | 53 |
| 1 | 4、0 | 70 | 32 / 40 | 80.0% | 40 |
| 2 | 0、1 | 73 | 22 / 29 | 75.9% | 51 |
| 3 | 1、2 | 75 | 13 / 18 | 72.2% | 62 |
| 4 | 2、3 | 76 | 19 / 23 | 82.6% | 57 |

默认划分的提示命中率在五轮中最高。第 0 轮和第 3 轮的原始集合都命中 75 题，筛选后却分别漏掉了 3 道和 5 道提示题的正确答案。只看原始覆盖率无法判断提示是否可靠。

按题号配对，200 道题中有 121 道两次都没有提示，21 道只有一次提示，58 道两次都有提示。这 58 道中，52 道的候选完全相同，6 道发生变化。各轮题目重叠，400 次评估只涉及 200 道题。下方的脚本测试会重建每轮的四份输入文件，核对命中数和逐题配对结果。

## 离线运行

从仓库根目录执行以下命令，无需模型权重。

```sh
julia --project=. scripts/mmlu_triage.jl
julia --project=. scripts/mmlu_triage.jl --html > triage.html
julia --project=. scripts/mmlu_triage.jl --json > summary.json
julia --project=. scripts/mmlu_triage.jl --jsonl > decisions.jsonl
```

HTML 展示汇总数字，不包含题号或标准答案。JSON 的 `fit`、`audit`、`policy`、`evaluation` 分别对应四个阶段。无可用校准题时 `rank` 和 `threshold` 均为 `null`。正无穷阈值也写作 `null`，但保留秩。

JSONL 每题只有题号、处理方式、原审核原因和候选字母。比如下面这道题，分差不足以自动作答，复核时可以优先看 B、C、D。

```json
{"id":"mmlu/abstract_algebra/8","action":"shortlist","reason":"low_margin","choices":["B","C","D"]}
```

自备数据时，依次提供四份 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 的 `mmlu_loglikelihood` 逐题记录。四份文件都要非空，每条记录的题号与 `prompt_sha256` 都须唯一。脚本检查格式和重复情况，无法仅凭分数验证模型版本或样本独立性。

```sh
julia --project=. scripts/mmlu_triage.jl margin.jsonl audit.jsonl sets.jsonl test.jsonl \
    --max-risk 0.25 --confidence 0.95 --coverage 0.9 --temperature 1 --html > report.html
```

## 在 Julia 中使用

下面用合成分数演示三种处理方式。为便于手算，审核样本重复了同一组分数，真实评估要使用相互独立的题目。

```julia
using LifeAI

report(values...) = (; ranking=:sum,
    results=[(; token_ids=[i], logprob=s) for (i, s) in enumerate(values)])
fit = fit_continuation_margin(report(-2, 0), 2)
audit = audit_continuation_margin(fit, fill(report(-3, 0), 12), fill(2, 12))
policy = fit_continuation_triage(audit, report(-7, -1, -7, 0), 2; coverage=0.5)

held = [report(-9, -9, -7, 0), report(-8, -1, -8, 0), report(-7, -1.5, -7, 0)]
decisions = apply_continuation_triage(policy, held)
@assert [r.action for r in decisions] == [:answer, :shortlist, :review]
@assert decisions[2].indices == [2, 4]

q = evaluate_continuation_triage(policy, held, [4, 4, 4])
@assert q.answered == q.shortlisted == q.reviewed == 1
```

`apply_continuation_triage` 只需要完整分数，也可以传入 `(policy, prompts, candidates)` 对一条或多条已预填充的提示词打分。作答和缩小范围共用同一份分数。返回的 `reason` 解释作答规则为何接受或拒绝，`indices` 是原始候选的下标，从 1 开始。

`evaluate_continuation_triage` 将自动作答的错误率记为 `risk`，展示候选中含正确答案的比例记为 `shortlist_coverage`，分母为零时均返回 `nothing`。如果正确答案不在候选里，可将评估标签写为 `nothing`，自动作答或展示候选都计为未命中。用于校准集合的拒答题必须有正确候选。

## 真实权重核对

CPU 示例加载 Qwen3-0.6B 的 Float32 权重。八个学科各取前四题，按编号分成四组，每组八题。第一组未找到满足限制的门槛，最终八题均需人工判断。目标覆盖率为 75% 时，四题有提示，其中三题保留正确答案。目标提高到 90% 后，八道校准题需要取第九个次序统计量，阈值按约定为正无穷，八题均无提示。

本次复算的 32 题首选项都与仓库中的参考结果一致，候选对数概率的最大绝对差约为 `8.89e-5`。在两档覆盖率下，示例还分别对留出集的前两题做批量预填充推理，结果与复用完整打分报告一致。

## 复现检查

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_triage.jl)覆盖重复候选、缺失答案和空校准集。[脚本测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_triage.jl)检查四组数据隔离和导出内容。[压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter215_qwen3_continuation_triage/stress_continuation_triage.jl)用分步计算的结果核对组合接口。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_continuation_triage.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_mmlu_triage.jl
julia --project=. -O0 test/episodes/episode10*/chapter215*/stress_continuation_triage.jl

# 仅此命令需要将 MODEL_DIR 指向本地模型目录
julia --project=. -O0 examples/qwen3_continuation_triage.jl "$MODEL_DIR"
```
