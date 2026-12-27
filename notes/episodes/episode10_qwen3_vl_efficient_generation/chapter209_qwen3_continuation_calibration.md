# Chapter 209 — 在独立题集上检验温度校准

[Episode 10](README.md) · [校准接口](../../../src/eval/continuation_calibration.jl) · [MMLU 脚本](../../../scripts/calibrate_mmlu_scores.jl) · [Qwen3-0.6B 示例](../../../examples/qwen3_continuation_calibration.jl)

[第 208 章](chapter208_qwen3_continuation_quality.md)在同一组题上比较了不同温度。现在先在一组有标注的题上选择温度，固定后再用另一组题检验。这样可以看到，给定的相对权重能否更好地反映模型在新题上的表现。

正温度不会改变候选的分数排序。模型选错时，过分集中的权重会让正确答案的负对数似然很大。提高温度可以缓和这种损失，同时也会降低原本答对的题目的首选权重。两者合起来是否划算，需要在独立题集上检查。

## 从一个可以手验的例子开始

有四道二选一题。每道题中，模型都给第一个选项 75% 的相对权重。四题里恰好三题的正确答案是第一项。在下列三个温度中，温度 1 与这个经验频率吻合。

```julia
using LifeAI

row(id, p) = (; token_ids=[id], logprob=log(p))
report = (; ranking=:sum, results=[row(1, 0.75), row(2, 0.25)])
fit = fit_continuation_temperature(fill(report, 4), [1, 1, 2, 1];
                                   temperatures=(0.5, 1, 2))
@assert fit.temperature == 1
@assert fit.trials[2].mean_brier ≈ 3/8

held_out = (; ranking=:sum, results=[row(1, 0.4), row(2, 0.6)])
quality = evaluate_continuations(held_out, 2; temperature=fit.temperature)
@assert quality.mean_nll ≈ -log(0.6)
```

实际使用时，用 `score_hf_continuations` 取得两组完整报告。调用 `fit_continuation_temperature(calibration_reports, calibration_targets)` 取得 `fit`，再把 `fit.temperature` 传给另一组题的 `evaluate_continuations` 或 [`continuation_distribution`](chapter207_qwen3_continuation_distribution.md)。这个温度只作用于整条候选的分数，不改变模型逐词元生成时的采样参数。

| 设置 | 行为 |
|---|---|
| `temperatures` | 默认依次比较 0.5、1、2、4。可传非空元组或向量。转成 Float64 后必须互异、有限且为正。 |
| `metric=:nll` | 选择平均负对数似然最小的温度，单位为 nat。 |
| `metric=:brier` | 选择平均多类 Brier 分数最小的温度。每题先把各选项的概率误差平方后求和。 |
| 标准答案 | 传原始候选下标，重复项按词元序列映射到首次出现的位置。缺席用 `nothing`，这道题仍会校验，但不参与选温度。 |
| 结果 | `count` 和 `covered` 分别为题数和有正确选项的题数。`trials` 按输入顺序保留各温度的两种平均损失。并列时保留最先给出的温度。 |

如果整个校准集都没有正确选项，或所选指标在全部温度上都不有限，接口会报错。前 K 名报告可能漏掉正确选项或其他有权重的候选，因此只接受完整报告。

## 40 题选择温度，160 题检验

在仓库根目录运行。第一条命令使用默认设置，第二条演示如何更换指标和候选温度。

```sh
julia --project=. scripts/calibrate_mmlu_scores.jl
julia --project=. scripts/calibrate_mmlu_scores.jl --metric brier --temperatures 1,2,4
```

不传文件时，脚本复用[第 37 章保存的 Qwen3-0.6B Float32 分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)，无需重新推理。每个学科有 25 题，从题目 ID 中读取编号，将 0、5、10、15、20 号题放入校准集，其余放入评估集。8 个学科采用相同的规则，文件行序不影响分组。

| 校准温度 | 40 题平均 NLL | 40 题平均 Brier |
|---:|---:|---:|
| 0.5 | 2.911772 | 0.946802 |
| 1 | 1.800512 | 0.806450 |
| 2 | 1.423265 | 0.720983 |
| 4 | 1.346938 | 0.714626 |

两种指标在默认的四档中都选择了 4。用这个固定值评估其余题目，结果如下。

| 160 道评估题 | 答对题数 | 准确率 | 平均 NLL | 平均 Brier |
|---|---:|---:|---:|---:|
| 温度 1 | 52 | 32.5% | 1.904754 | 0.895109 |
| 温度 4 | 52 | 32.5% | 1.372529 | 0.741352 |

每道题的首选都没变。两项损失都略低于四个选项等权的基线（NLL 为 1.386294，Brier 为 0.75）。这里的 4 是给定四档中的最优值，恰好位于搜索范围上端。第 208 章已经展示过这批题的汇总结果，因此这次分组用于演示方法。部署时应在目标任务上另备校准集和未参与开发的测试集。

## 使用自己的两份逐题分数

先在不同题集上运行 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 的 `mmlu_loglikelihood` 协议。两份 JSONL 依次传入，第一份用于选择温度，第二份只用于评估。使用同一模型、提示词格式、候选顺序及评分方式，保留题目的原始 ID。

```sh
julia --project=. scripts/calibrate_mmlu_scores.jl calibration.jsonl evaluation.jsonl \
  --metric nll --temperatures 0.5,1,2,4
```

文件沿用[第 208 章格式](chapter208_qwen3_continuation_quality.md)。脚本拒绝两个题集之间重复的题目 ID。若两边的记录均提供 `prompt_sha256`，还会检查相同提示词，即使题目 ID 不同。缺少哈希时只能靠 ID 识别相同题目。两种检查都无法发现改写后的近似重复。直接调用 Julia 接口时，报告不一定带题目 ID，调用者需在打分前划分好题集。

## 复用分数的成本

每道题只校验和去重一次。保存有正确选项的题目的分数、首选位置和目标位置。后续温度共用概率与对数权重缓冲区，并复用一组逐题损失。原报告保持不变，增加温度档数无需再次解码。

[CPU 基准](../../../benchmarks/continuation_calibration.jl)构造 1,024 道题，896 道有正确选项。每题 8 项候选中有 6 个不同答案。总分和逐词元均值交替使用。脚本对 0.5 到 6.0、间隔 0.5 的 12 档温度逐一核对两种损失，两条路径都选中温度 3。

| 计算 12 档温度的方式 | 中位耗时 | 累计分配量 |
|---|---:|---:|
| 每档调用一次 `evaluate_continuations` | 29.298 毫秒 | 13,969,552 字节 |
| 一次调用 `fit_continuation_temperature` | 6.825 毫秒 | 1,003,696 字节 |

测试使用 Julia 1.12.6、`-O0`、Zen 4 CPU，预热后交替测量 15 轮，耗时和分配量均取中位数。复用分数后这一组计算约快 4.29 倍，累计分配减少 92.8%。测量从完整报告开始，不包含模型推理。

极小权重还会影响温度选择。例如首选分数为 0，其余 100 项各为 −746，正确答案为首选。温度为 1 时，每个非首选权重在 Float64 下都舍入为 0，合计却有约 `1.04e-322`。逐项舍入后求和会把温度 1 和 0.9 的 NLL 都算成零。现在当尾部总和接近下溢时，先按相同倍数放大再求和，最后缩回原尺度。两档温度可以正确区分，选择 0.9。熵的计算也保留了这些小权重的合计贡献。

## 真实权重核对

[小型示例](../../../examples/qwen3_continuation_calibration.jl)用本地 Qwen3-0.6B Float32 权重在 CPU 上重新计算 16 道题的分数。修订版为 `c1899de289a04d12100db370d81485cdf75e47ca`，窗口长度为 512。每科取编号 0 的题做校准，编号 1 的题做评估。每个选项的前导空格都保留，并核对提示词和选项分别编码后拼接的结果与联合编码一致。

8 道校准题同样选出温度 4。8 道评估题的首选与 Transformers 参考逐题相符，32 个选项的对数分数最大绝对差约为 `8.89e-5`。模型和参考结果都答对了 **0/8**。温度从 1 提到 4，平均 NLL 从 2.534123 降至 1.517332，平均 Brier 从 1.292688 降至 0.834528。这一小批题用于核对评分和校准流程。模型在这 8 道题上降低了错误选项的权重，却没有纠正任何一道题的首选。

## 复现

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_calibration.jl)检查指标选择、并列、原始下标与解码次数。[独立压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter209_qwen3_continuation_calibration/stress_continuation_calibration.jl)以 1,152 位 BigFloat 验证极端数值及随机批次。[分集测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_calibration.jl)核对冻结分数、跨文件重复以及改变评估集答案后拟合结果不变。

本章的 86 项接口检查、202 项压力检查和 39 项分集检查均在 CPU 上通过。最后一条命令需要本地 Qwen3-0.6B 权重。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_continuation_calibration.jl
julia --project=. -O0 test/episodes/episode10*/chapter209*/stress_continuation_calibration.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_mmlu_calibration.jl
julia --project=. -O0 benchmarks/continuation_calibration.jl
julia --project=. -O0 examples/qwen3_continuation_calibration.jl "$MODEL_DIR"
```
