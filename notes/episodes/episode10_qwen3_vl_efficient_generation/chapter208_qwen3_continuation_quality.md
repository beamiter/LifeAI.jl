# Chapter 208 — 候选覆盖率与答题质量

[Episode 10](README.md) · [评估接口](../../../src/eval/continuation_quality.jl) · [真实权重示例](../../../examples/qwen3_continuation_quality.jl) · [离线复算脚本](../../../scripts/evaluate_mmlu_scores.jl)

[上一章](chapter207_qwen3_continuation_distribution.md)给意大利首都这道题列了北京、东京和巴黎。无论模型多偏好某个选项，都选不出罗马。评估一批题时，需要同时回答两个问题。候选列表覆盖了多少道题的正确答案？在有机会答对的题目中，模型选对了多少？

## 用原始下标标注答案

`evaluate_continuations` 接受 `score_hf_continuations` 返回的完整报告。用从 1 开始的原始候选下标标注答案。确定答案缺席时，显式传入 `nothing`。下面用两组预先计算的分数说明各个分母。

```julia
using LifeAI

row(id, p) = (; token_ids=[id], logprob=log(p))
a = (; ranking=:sum, results=[row(1, 0.1), row(2, 0.3), row(2, 0.3)])
b = (; ranking=:sum, results=[row(1, 0.2), row(2, 0.2)])
q = evaluate_continuations([a, b, a], (3, 2, nothing))

@assert q.covered == 2 && q.correct == 1
@assert q.coverage == 2/3 && q.accuracy == 1/3 && q.covered_accuracy == 1/2
@assert q.results[1].target_index == 2
@assert q.results[1].probability ≈ 0.75
@assert q.results[3].nll === nothing
@assert q.mean_nll ≈ -(log(0.75) + log(0.5)) / 2
@assert q.mean_brier ≈ (0.125 + 0.5) / 2
```

第一题的第 2、3 项词元相同，标注第 3 项也算选对。第二题分数并列，按输入顺序选第 1 项，标准答案是第 2 项，因此判错。第三题的标准答案不在候选中，计入总题数，单题损失留空。

| 字段 | 计算方式 |
|---|---|
| `coverage` | 有正确选项的题数 `covered` 除以总题数 `count` |
| `accuracy` | 答对题数 `correct` 除以总题数 |
| `covered_accuracy` | 答对题数除以有正确选项的题数 |
| `mean_nll` | 在有正确选项的题目上，取正确选项负对数权重的平均值，单位为 nat |
| `mean_brier` | 每题把各选项权重与正确答案指示值之差平方后求和，再在有正确选项的题目上取平均。范围为 0 到 2。 |

没有一道题包含正确答案时，后三项都为 `nothing`。缺少标注时应先补齐或另外筛选待评估的数据，不能把未知答案当作缺席。每题的 `results` 记录保留首选下标、标准答案首次出现的下标、对错、正确选项权重及两项损失。

单题调用 `evaluate_continuations(a, 3)` 也返回同样的汇总结构。成组调用的报告和答案要等长，按输入顺序逐一配对。不同题目可用不同候选。每份报告按自身的 `:sum` 或 `:mean` 排名归一化。前 K 名可能省略候选，不能用于计算完整分布的损失。

## 复算 200 道 MMLU 题

仓库保存了[第 37 章的参考分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)，由 Transformers 4.51.3 在 CPU 上用 Qwen3-0.6B Float32 生成。复算脚本核对[题库](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/eval_tasks.json)的 SHA-256，按题目 ID 对齐标准答案，并将从 0 开始的标注转换为 Julia 下标。四个字母各有一份对数分数，脚本用局部编号 1 到 4 区分它们，无需加载权重或分词器。

```sh
julia --project=. scripts/evaluate_mmlu_scores.jl
julia --project=. scripts/evaluate_mmlu_scores.jl --temperature 2
```

| 温度 | 答对题数 | 准确率 | 平均 NLL | 平均 Brier |
|---:|---:|---:|---:|---:|
| 0.5 | 70 / 200 | 35% | 3.044160 | 1.025782 |
| 1 | 70 / 200 | 35% | 1.883905 | 0.877377 |
| 2 | 70 / 200 | 35% | 1.468153 | 0.771198 |

改变正温度不会改变首选下标。温度为 1 和 2 时，预测、标准答案和对错标记都与参考文件逐题一致。两项损失越小越好。在这批题上，温度为 2 时两项损失都低于温度为 1 时的值，但仍高于四个选项等权时的 `log(4) ≈ 1.386294` 和 `0.75`。这组结果展示了准确率看不到的差别。选择部署温度时，应使用独立验证集。

也可以直接读取 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 的 `*_mmlu_loglikelihood_items.jsonl`。每行需要唯一的 `id`、协议 `mmlu_loglikelihood`、标准答案 `expected`（A 至 D）及按字母顺序排列的四个 `detail.logprobs`。脚本跳过空白行，从分数重新判断对错。读取 JSONL 时使用文件内的题目和标注，支持子集或自定义题集。比较不同运行前应核对题集和精度设置。

```sh
julia --project=. scripts/evaluate_mmlu_scores.jl "$ITEMS_JSONL" --temperature 2
```

本地还用 Qwen3-0.6B BF16 在 CPU 上重新跑了前两题，核对实际生成的 JSONL。评测脚本现在仅在 GPU 路径加载 LuxCUDA 和 CUDA。调整前后两份逐题文件逐字节一致，复算的首选和对错标记都与原记录相符。这两题用于检查文件衔接，不参与上表的 Float32 汇总。

```sh
out_dir=$(mktemp -d)
julia --project=. -O0 scripts/run_qwen3_eval.jl "$MODEL_DIR" --cpu \
  --protocols mmlu_loglikelihood --mmlu-limit 2 --context 256 \
  --variant qwen3_0_6b --revision c1899de289a04d12100db370d81485cdf75e47ca \
  --label smoke --out "$out_dir"
julia --project=. scripts/evaluate_mmlu_scores.jl "$out_dir/smoke_mmlu_loglikelihood_items.jsonl"
```

## 回到首都题

[示例](../../../examples/qwen3_continuation_quality.jl)沿用第 207 章的四个提示词和候选列表 `["北京。", "东京。", "东京。", "巴黎。"]`。法国、日本、中国和意大利的答案标注为 `(4, 3, 1, nothing)`。补入“罗马。”时只对意大利题重新打分，保留其余三份报告。两组都在已有分数上切换温度。

以下为 Qwen3-0.6B 的 Float32 CPU 结果，使用修订版 `c1899de289a04d12100db370d81485cdf75e47ca` 和静态缓存。日本题标注了第二个“东京”，评估时映射到第 2 项。

| 意大利题包含罗马 | 温度 | 覆盖率 | 总体准确率 | 覆盖题准确率 | 平均 NLL | 平均 Brier |
|---|---:|---:|---:|---:|---:|---:|
| 否 | 1 | 75% | 75% | 100% | 0.000608 | 0.00000129 |
| 是 | 1 | 100% | 100% | 100% | 0.000575 | 0.00000105 |
| 否 | 2 | 75% | 75% | 100% | 0.022193 | 0.00121262 |
| 是 | 2 | 100% | 100% | 100% | 0.024499 | 0.00125972 |

两次运行中模型都答对了所有有正确选项的题目。总体准确率从 75% 升到 100%，原因是第四题终于有了正确选项。补入罗马前后的损失分别基于三题和四题，不能单凭差值判断模型优劣。

## 数值检查与复现

NLL 直接使用归一化的对数权重。例如两个分数相差 1,000 时，较低的权重在 Float64 中可能已下溢为 0，其负对数权重仍能保留为 1,000。计算平均值时先按最大损失缩放，避免多个有限损失相加溢出。计算 Brier 分数时，正确选项的残差用 `expm1(logp)`，即使显示的权重已舍入为 1，也能保留很小的误差。

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_quality.jl)覆盖重复标签、并列、缺席、偏移视图和动静态缓存。[离线复算测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_score_replay.jl)核对参考答案及 JSONL 输入。[压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter208_qwen3_continuation_quality/stress_continuation_quality.jl)使用 1,152 位 BigFloat 独立计算随机批次及极端分数的结果。

Julia 1.12.6 下本章的 122 项接口检查、40 项复算检查和 618 项压力检查全部通过。真实权重实验使用 CPU，未验证 GPU 路径。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 -t2 test/episodes/episode02*/chapter09*/test_continuation_quality.jl
julia --project=. test/episodes/episode07*/chapter37*/test_mmlu_score_replay.jl
julia --project=. test/episodes/episode10*/chapter208*/stress_continuation_quality.jl
julia --project=. -O0 examples/qwen3_continuation_quality.jl "$MODEL_DIR"
```
