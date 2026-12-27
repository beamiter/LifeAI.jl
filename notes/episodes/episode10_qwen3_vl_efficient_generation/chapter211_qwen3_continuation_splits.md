# Chapter 211 — 校准题的选择如何影响预测集合

[Episode 10](README.md) · [分组评估接口](../../../src/eval/continuation_splits.jl) · [MMLU 脚本](../../../scripts/compare_mmlu_splits.jl) · [真实权重示例](../../../examples/qwen3_continuation_splits.jl)

[第 210 章](chapter210_qwen3_continuation_sets.md)用 40 道题校准预测集合，在其余 160 道题上保留了 151 个正确答案。换一批校准题，同一个模型还会保留相同的选项吗？

以 `mmlu/econometrics/6` 为例，正确答案是 A。这道题属于第 1 组。用第 0、2、3、4 组分别校准，保留的选项依次为 ABCD、ABC、B、ABC。模型打分始终相同，却有一次只留下了错误选项 B。用第 1 组校准时，这道题参与了阈值计算，因此不计入自身的评估。

## 复现五组对照

在仓库根目录运行，默认读取[第 37 章保存的 Qwen3-0.6B 分数](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/fixtures/mmlu_loglikelihood_reference_qwen3_0_6b.json)，无需下载模型。

```sh
julia --project=. scripts/compare_mmlu_splits.jl
julia --project=. scripts/compare_mmlu_splits.jl --csv > splits.csv
julia --project=. scripts/compare_mmlu_splits.jl --jsonl > questions.jsonl
```

每个学科有 25 道题，按题号除以 5 的余数分组。每轮用其中一组的 40 道题校准，在其余 160 道题上评估。温度为 1，目标覆盖率为 90%，每组的阈值均为校准题正确选项中第 37 小的负对数似然。表中“命中”表示集合包含正确答案。

| 校准组 | 阈值 | 命中 | 实测覆盖率 | 平均选项数 | 保留全部四项 | 只保留一项时答对的题数 |
|---:|---:|---:|---:|---:|---:|---:|
| 0 | 5.038824 | 151/160 | 94.375% | 3.66250 | 119 | 2/2 |
| 1 | 4.657214 | 148/160 | 92.500% | 3.54375 | 104 | 2/4 |
| 2 | 4.626244 | 146/160 | 91.250% | 3.51875 | 99 | 1/3 |
| 3 | 3.716983 | 139/160 | 86.875% | 3.26875 | 77 | 5/8 |
| 4 | 4.727720 | 150/160 | 93.750% | 3.60625 | 108 | 1/1 |

第 3 组的阈值最低，平均保留选项最少，覆盖率也低于目标。每轮同时改变了校准集和评估集，直接比较两行没法分清阈值变化和题目难度各自贡献了多少。为此，逐题导出只比较同一道题未参加校准的四轮。

| 四次评估中命中几次 | 0 | 1 | 2 | 3 | 4 |
|---|---:|---:|---:|---:|---:|
| 题数 | 13 | 1 | 3 | 5 | 178 |

200 道题中，55 道的集合大小有变化，9 道的命中状态有变化。**104 道题四次都保留了全部选项**。这解释了为什么始终命中也不一定能帮助用户排除选项。

五轮共评估了 800 次，只有 200 道不同的题。题目反复使用，各轮结果相关。分割共形预测的边际覆盖结论依赖校准题与新题可交换等条件，不能保证每个固定分组都达到目标。请在查看结果前固定分组和温度，避免挑选表现最好的分组来报告效果。

## 一个可以手算的例子

三道二选一题的正确答案都是第一项，权重分别为 0.9、0.6、0.3。每道题单独成组，目标覆盖率是 50%。用第一题校准时，其他两题都没有达到 0.9 的候选。用第三题校准时，第一题保留一项，第二题保留两项。

```julia
using LifeAI

pair(p) = (; ranking=:sum, results=[(; token_ids=[1], logprob=log(p)),
                                    (; token_ids=[2], logprob=log1p(-p))])
reports = pair.([0.9, 0.6, 0.3])
run = evaluate_continuation_splits(reports, [1, 1, 1], [0, 1, 2]; coverage=0.5)
@assert [s.hits for s in run.splits] == [0, 1, 2]
@assert [s.mean_size for s in run.splits] == [0, 1, 1.5]
@assert run.results[2] == (; group=1, hits=1, min_size=0, max_size=2)
```

传入等长的报告、标准答案和分组向量或元组。组号可以不连续，必须是能用 `Int` 表示的非负整数，至少有两组。每题都会参与一次校准，因此每题都须有正确选项。报告使用相同的 `:sum` 或 `:mean` 排序。标准答案用从 1 开始的原始下标表示，重复词元序列按首次出现的位置归并。

- `run.splits` 按组号升序排列，包含校准题数、秩、阈值、评估题数和命中率等。`get(s.size_counts, k, 0)` 是保留 k 项的题数。`full_count` 按每道题去重后的候选数判断是否全部保留。只有一个候选的题可以同时计入 `full_count` 和 `singleton_count`。
- `run.results` 保持输入顺序。每题记录所属组、命中次数和集合大小的最小值、最大值。每题的评估次数均为组数减一。需要查看某一轮完整的选项及其权重时，可用[第 210 章的单次校准接口](chapter210_qwen3_continuation_sets.md)。

## 使用自己的 MMLU 文件

```sh
julia --project=. scripts/compare_mmlu_splits.jl items.jsonl \
  --groups 5 --coverage 0.9 --temperature 1 --jsonl > questions.jsonl
```

输入为 [run_qwen3_eval.jl](../../../scripts/run_qwen3_eval.jl) 的 `mmlu_loglikelihood` 逐题结果。脚本按 ID 最后一个斜杠后的十进制非负整数取余，文件顺序不改变分组。每个余数都须有题目。脚本拒绝重复 ID 和跨组重复的提示词哈希。缺少 `prompt_sha256` 时，换了 ID 的重复提示可能漏检。使用其他分组规则时，直接将组号传给 Julia 接口。

`--csv` 按组输出统计，包含保留 0 到 4 项的题数。`--jsonl` 每道题输出一条记录，例如开头那道题对应下面的结果。

```json
{"id":"mmlu/econometrics/6","group":1,"hits":3,"attempts":4,"min_size":1,"max_size":4}
```

## 按阈值顺序统计

每题只需一次候选去重和归一化。先从各组标准答案分数中选出阈值，按阈值从小到大排序。一个选项一旦达到门槛，就会在后续更宽松的阈值下一直保留。对每道题，按权重从大到小处理不同候选，二分查找它们首次进入集合的位置。并列权重同时进入集合。

在相邻两个加入位置之间，集合大小和命中状态都不变。扣除这道题自己参与校准的位置后，只需记录每段开始和结束时的计数变化。依次累加即可得到每组的统计和大小分布。这样无需保存题数乘以组数的预测矩阵，也无需按组反复执行模型推理。

[CPU 基准](../../../benchmarks/continuation_splits.jl)生成 2,048 道题，每题有 5 条候选，其中 4 条互不相同。基线按组分别调用第 210 章的校准与评估接口。两种实现都统计各组的阈值、命中数、集合大小分布和每道题的命中次数、最小及最大集合大小。每轮计时后核对结果。Julia 1.12.6 在 Zen 4 CPU 上用 `-O0` 运行，预热后交替测量 9 轮，取中位数。测量从已打分的报告开始，不包含模型推理。

| 组数 | 逐组复算耗时 | 按阈值统计耗时 | 逐组复算累计分配 | 按阈值统计累计分配 |
|---:|---:|---:|---:|---:|
| 4 | 85.084 毫秒 | 7.789 毫秒 | 15,488,160 字节 | 2,176,360 字节 |
| 16 | 325.420 毫秒 | 6.893 毫秒 | 69,310,752 字节 | 2,319,704 字节 |
| 64 | 1,561.977 毫秒 | 5.344 毫秒 | 284,800,832 字节 | 2,560,648 字节 |

逐组复算会多次构造同一道题的概率分布。按阈值统计时，每题只构造一次分布。64 组时累计分配减少约 99.1%。短任务耗时会有波动，这组测量不能推断增加分组会缩短耗时。

## 真实权重下的跨学科对照

[示例](../../../examples/qwen3_continuation_splits.jl)在 CPU 上加载 Qwen3-0.6B Float32 权重，修订版为 `c1899de289a04d12100db370d81485cdf75e47ca`，窗口长度为 512。每科取 0、1 号题，用同一学科的两题校准，其他七个学科共 14 题用于评估。每题接受七个不同阈值的检验。三档目标共 24 次分组，集合大小分布与 Transformers 参考分数逐组复算的结果相同。

| 目标覆盖率 | 每组校准秩 | 各组保留正确答案的题数范围 | 命中状态有变化 | 集合大小有变化 |
|---:|---:|---:|---:|---:|
| 25% | 1 | 0 至 11 / 14 | 10/16 | 13/16 |
| 50% | 2 | 4 至 14 / 14 | 9/16 | 16/16 |
| 90% | 3 | 均为 14 / 14 | 0/16 | 0/16 |

目标为 50% 时，使用抽象代数两题校准，另外 14 题中有 4 题命中。改用道德情景两题校准，另外 14 题全部命中，平均每题保留约 3.79 项。目标为 90% 时，每组只有两题，秩为 3，阈值必为正无穷，所有选项都被保留。这里有意让校准和评估来自不同学科，数据也很少，结果仅用于检查算法在分组变化时的行为。

## 复现测试

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_splits.jl)覆盖不等长组、稀疏组号、偏移下标、重复候选和非法输入。[压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter211_qwen3_continuation_splits/stress_continuation_splits.jl)逐组对照单次校准与评估的结果，并用 16,384 个单题组核对递增阈值下的命中数。[脚本测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_splits.jl)验证冻结分数、乱序输入、跨组重复和导出格式。

三组测试分别通过 73、252、48 项检查。另用 Python 的 80 位十进制精度独立复算，核对了默认设置下 CSV 的 5 组统计及 JSONL 的全部 200 条记录。最后一条命令需要本地 Qwen3-0.6B 权重。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_continuation_splits.jl
julia --project=. -O0 test/episodes/episode10*/chapter211*/stress_continuation_splits.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_mmlu_splits.jl
julia --project=. -O0 benchmarks/continuation_splits.jl
julia --project=. -O0 examples/qwen3_continuation_splits.jl "$MODEL_DIR"
```
