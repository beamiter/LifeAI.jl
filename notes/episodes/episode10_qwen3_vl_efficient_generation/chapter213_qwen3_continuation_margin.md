# Chapter 213 — 多大的分差才值得作答

[Episode 10](README.md) · [校准与推理](../../../src/eval/continuation_margin.jl) · [离线脚本](../../../scripts/mmlu_margin_policy.jl) · [真实权重示例](../../../examples/qwen3_continuation_margin.jl)

如果模型必须在四个选项中选出一个，允许拒答能少犯多少错？[第 203 章](chapter203_qwen3_continuation_decisions.md)已经能按第一名与第二名的分差拒答。本章用一组有答案的题选择门槛，固定门槛后再给另一组题打分。

在第 37 章的 Qwen3-0.6B 参考分数上，用 40 道题校准，要求已经作答的题中最多错 25%。满足条件且作答最多的门槛让模型答了 8 道，错了 2 道。用同一门槛评估另外 160 道题，模型答了 20 道，错了 12 道。**校准集上恰好达到的 25%，到了留出集上是 60%。**

## 先看分母

| 指标 | 校准集 | 留出集 |
|---|---:|---:|
| 总题数 | 40 | 160 |
| 答对 / 答错 / 拒答 | 6 / 2 / 32 | 8 / 12 / 140 |
| 作答率 | 8 / 40 = 20% | 20 / 160 = 12.5% |
| 作答错误率 | 2 / 8 = 25% | 12 / 20 = 60% |

这 160 题全部作答时，模型答对 52 题，答错 108 题。加上分差门槛后，少给出了 96 个错误答案，也放弃了 44 个本来可以答对的答案。是否值得取决于答错和拒答各自的代价。

[第 212 章](chapter212_qwen3_continuation_curve.md)的覆盖率衡量正确答案是否出现在预测集合里。本章每题至多给出一个答案，作答率的分子是模型给出答案的题数。模型可以在一道题上作答却没有答对。

## 复现与导出

在仓库根目录执行以下命令。默认读取[第 37 章的冻结分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)，无需下载模型。每个学科取编号除以 5 余 0 的五题校准，余下二十题留出。

```sh
julia --project=. scripts/mmlu_margin_policy.jl
julia --project=. scripts/mmlu_margin_policy.jl --html > margin.html
julia --project=. scripts/mmlu_margin_policy.jl --csv > calibration.csv
julia --project=. scripts/mmlu_margin_policy.jl --jsonl > decisions.jsonl
julia --project=. scripts/mmlu_margin_policy.jl --rotate > rotation.csv
```

- HTML 并排显示两组的结果，展开可查看拒答原因。文件只包含汇总数据，无外链或脚本。
- CSV 按分差从高到低列出每个校准门槛。选中的行标记为 `selected=1`。全部平票时只有表头。
- JSONL 按留出题的输入顺序给出题号、分差、原因、预测、正确答案和是否答对。拒答时 `prediction` 为 `null`，`correct` 为 `false`。复算错误率时须先筛出 `reason="accepted"` 的记录。
- `--rotate` 只用内置题集，轮换五组校准题并导出 CSV。无门槛或没有作答时，相应的门槛或错误率留空。

还可以传入 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 按 `mmlu_loglikelihood` 协议生成的两份逐题记录，先校准再评估。请使用同一模型、同一候选构造方式和互不重叠的题集。脚本从 `detail.logprobs` 重算分差和判定，检查题号及提供的 `prompt_sha256`，但无法验证模型版本。缺失哈希时无法识别换了题号的相同提示词。

```sh
julia --project=. scripts/mmlu_margin_policy.jl train_items.jsonl held_out_items.jsonl --max-risk 0.2
```

## 门槛怎样选

每题先按词元序列去重，再取排名前两项的分数之差。第一名并列时始终拒答。将正分差从大到小排序，相同分差一起纳入。每纳入一整组，就更新一次累计错误率。保留所有满足上限的门槛中作答最多的一个。

不能在首次超限时停止。在默认 40 题上，把上限改成 20%，答到第 4 题时已经错了 1 题，错误率为 25%。再纳入三道答对的题，错误率就降到 1/7，最终应答 7 道。若在等分差的中间截断，还会得到实际门槛无法实现的作答数。

对 n 道题只需排序一次，再扫描一次。每题不必为每个门槛重新打分。门槛只取校准集中观察到的正分差，即使允许 100% 错误率，低于最小校准分差的新题也会被拒答。默认示例将上限改为 1 后，留出集作答 159 题。

## 换一组校准题

固定上限 25%，每轮用 40 题校准，另 160 题评估。下表的分差仅为展示而舍入，判定使用完整的 Float64 值。

| 校准组 | 选中分差 | 校准答错 / 作答 | 留出答错 / 作答 | 留出作答错误率 |
|---:|---:|---:|---:|---:|
| 0 | 2.346378 | 2 / 8 | 12 / 20 | 60% |
| 1 | 无 | 0 / 0 | 0 / 0 | 未定义 |
| 2 | 1.564398 | 2 / 8 | 31 / 50 | 62% |
| 3 | 无 | 0 / 0 | 0 / 0 | 未定义 |
| 4 | 5.418127 | 0 / 1 | 0 / 0 | 未定义 |

第 1、3 组找不到达标门槛。第 4 组能找到一个门槛，但没有任何留出题达到它。两种情况都没有作答，不能把错误率记成零。各轮留出题有重叠，这些结果只反映同一批题对分组的敏感性。若根据这些结果调整上限，还需要新的测试题检验最终策略。

## 在 Julia 中复用门槛

```julia
using LifeAI

pair(m) = (; ranking=:sum, results=[(; token_ids=[1], logprob=-1.0),
                                    (; token_ids=[2], logprob=-1.0-m)])
fit = fit_continuation_margin(pair.([4, 3, 2, 2, 1]), [1, 2, 1, 1, 2]; max_risk=0.25)
@assert fit.min_margin == 2.0
reports = pair.([2, 0.5, 0])
decisions = apply_continuation_margin(fit, reports)
@assert [d.reason for d in decisions] == [:accepted, :low_margin, :tie]
q = evaluate_continuation_margin(fit, reports, [2, 1, 1])
@assert q.answered == 1 && q.risk == 1.0
```

| 调用 | 返回内容 |
|---|---|
| `fit_continuation_margin(reports, targets; max_risk=0.25)` | 校准题数、排序规则、允许的作答错误率上限、选中门槛和所有可选点。门槛为 `nothing` 时一律拒答。 |
| `apply_continuation_margin(fit, report)` | `best_index`、`margin` 和 `reason`。只在 `:accepted` 时返回选项下标，拒答时为 `nothing`。也支持一批报告。 |
| `apply_continuation_margin(fit, prompt, candidates)` | 对预填充提示词精确搜索两个得分最高的不同候选。多条提示词共用候选列表，每条独立决定是否作答。 |
| `evaluate_continuation_margin(fit, reports, targets)` | 作答、正确和错误题数，作答率、作答错误率、作答准确率，以及逐题结果。零作答时后两个比率均为 `nothing`。 |

报告来自 `score_hf_continuations`，必须完整、按输入顺序排列，使用一致的 `:sum` 或 `:mean` 排序。分数和分差都须为有限 Float64。每题至少有两个不同的词元序列。目标下标从 1 开始，重复候选映射到首次出现的位置。标准答案缺失时传 `nothing`，这道题一旦作答便计错。

平票优先返回 `:tie`。其余问题若没有可用门槛则返回 `:no_threshold`，分差小于门槛时返回 `:low_margin`，恰好达到门槛即可作答。准备好模型后，可以直接在已预填充的提示词上使用同一门槛。

```julia
labels = prepare_hf_candidates(bundle, [" A", " B", " C", " D"])
prompt = prepare_hf_scoring(bundle, prompt_ids; max_candidate_tokens=labels.longest)
decision = apply_continuation_margin(fit, prompt, labels)
```

实际推理请使用同一模型、同一打分协议和同类题目校准得到的 `fit`。上面的两选项示例仅用于说明门槛如何计算。

## 真实权重与快速推理核对

用 Qwen3-0.6B 的 Float32 权重在 CPU 上重新打分，上下文上限为 512 词元。每个学科取编号 0、1、2 的三道题。编号 0 的 8 题用于校准，其余 16 题用于评估。24 题的首选项与参考分数全部一致，前两名分差与参考值的最大绝对差约为 0.000073。

| 允许的校准错误率 | 选中分差 | 留出作答 | 留出答对 | 留出作答错误率 |
|---:|---:|---:|---:|---:|
| 25% | 无 | 0 / 16 | 0 | 未定义 |
| 50% | 0.285761 | 14 / 16 | 2 | 85.71% |

这里用两档上限分别检查无门槛和有门槛的行为。示例对前两道留出题额外准备可重复使用的提示词。两档上限下，批量搜索前两名和读取完整报告得到的下标、分差、作答或拒答原因完全一致。

## 复现检查

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_margin.jl)检查门槛边界、输入校验和批量推理。[压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter213_qwen3_continuation_margin/stress_continuation_margin.jl)在小样本上穷举所有门槛，与排序扫描逐点比较，另检查 16,384 个不同分差，并用 256 组随机多词元候选对照快速搜索与完整打分。[脚本测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_margin_policy.jl)覆盖题集隔离、分组、拒答与导出。

最后一条命令需要把 `MODEL_DIR` 设为本地 Qwen3-0.6B 权重目录。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_continuation_margin.jl
julia --project=. -O0 test/episodes/episode10*/chapter213*/stress_continuation_margin.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_mmlu_margin_policy.jl
julia --project=. -O0 examples/qwen3_continuation_margin.jl "$MODEL_DIR"
```
