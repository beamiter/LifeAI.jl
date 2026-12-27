# Chapter 219 — 题数固定时，最多能遗漏几次

[Episode 10](README.md) · [预算接口](../../../src/eval/shortlist_budget.jl) · [审核实现](../../../src/eval/continuation_shortlist_audit.jl) · [离线命令](../../../scripts/plan_shortlist_audit.jl)

**有 200 道新题时，按本例的保守展示率，可以约 90.29% 的概率收齐 34 份候选。** 若实际收齐 34 份，零遗漏时的遗漏率上界为 8.43%，一次遗漏就会超过 10% 的审核上限。

沿用[第 218 章](chapter218_qwen3_shortlist_pilot.md)的独立先导样本。40 题中有 13 题按原规则会展示候选，展示率的 95% 单侧下界约为 20.41%。审核采用 95% 单侧置信水平，要求遗漏率上界不超过 10%。我们希望收齐候选的概率至少为 90%。

| 新题数 | 可收齐的候选份数 | 收齐概率 | 该份数下最多允许遗漏 | 对应的遗漏率上界 |
|---:|---:|---:|---:|---:|
| 164 | 27 | 91.47% | 零遗漏也不足 | 10.50%（零遗漏） |
| 173 | 29 | 90.31% | 0 | 9.81% |
| 200 | 34 | 90.29% | 0 | 8.43% |
| 263 | 45 | 92.25% | 0 | 6.44% |
| 264 | 46 | 90.19% | 1 | 9.90% |
| 343 | 61 | 90.05% | 2 | 9.96% |

263 题到 264 题之间，表里的收齐概率下降了，因为目标由 45 份提高到 46 份。46 份恰好是允许 1 次遗漏的最小样本量。若直接假定展示率等于观测值 32.5%，264 题的结果会变成 76 份、3 次遗漏。报告将两种结果并列，便于了解样本不确定性对预算的影响。

## 如何计算

1. 对固定题数 `n` 和展示率 `q`，二分查找满足 `P(Binomial(n, q) ≥ k) ≥ assurance` 的最大整数 `k`。这个下限通常小于期望份数 `n × q`。
2. 在这 `k` 份候选中，找出单侧 Clopper–Pearson 上界不超过 `max_miss` 的最大遗漏次数。用正式审核函数的上界复查这个次数和下一次。最大题数为十亿，搜索无需创建与题数等长的数组。
3. `status == :ready` 时，`miss_budget` 是可接受的最大遗漏次数，可以为 0。`:insufficient` 表示零遗漏也不足，此时可查看 `zero_miss_upper`。`:no_shortlists` 表示给定概率下连一份也无法保证收齐。`:impossible` 表示有限样本无法证明遗漏率为零。无可用结果的字段在 Julia 中为 `nothing`，CSV 中留空。

展示规则和模型需要预先固定。假设新题与先导题独立同分布，两个单侧置信水平分别用于展示率和遗漏率。表中概率只回答能否收齐对应份数。审核时应使用全部实际结果，预先选定题数后只审核一次。请勿混入先导题或根据中途结果反复加题。

## 临界值如何判定

当收齐概率几乎等于目标时，直接比较浮点不完全贝塔函数的结果可能使答案相差一份。例如在 129 题、展示率 `0.03611459540938138` 的情况下，收齐 5 份的概率约为 `0.49999999999999984`。按 50% 目标只能规划 4 份。

[共用统计实现](../../../src/eval/continuation_statistics.jl)在概率接近判定线时，把 Float64 展示率还原为精确分数，分段合并相邻二项概率的比值与前缀和，直接比较有理数。正向规划、固定题数反推和先导估计共用这项处理。为控制计算量，精确比较适用于不超过 4,096 题的临界情况。若概率分母的二进制指数乘以样本量超过 262,144，则改用容斥公式。此时展示率很低，交错级数的相邻部分和可以给出概率上下界，直到两者对判定和舍入结果达成一致。超过 4,096 题时仍用浮点尾概率，极小尾部还会用对数计算。概率非常接近阈值时，大样本结果仍有舍入风险。

## 复现

```sh
julia --project=. scripts/plan_shortlist_audit.jl --questions 164,173,200,263,264,343 --pilot 13/40 --html > budget.html
julia --project=. scripts/plan_shortlist_audit.jl --questions 200,264 --pilot 13/40 --csv
julia --project=. scripts/plan_shortlist_audit.jl --questions 200 --shortlist-rate 0.325 --json
```

`--questions` 可以接受一个题数或逗号分隔的不同题数，按输入顺序输出。它与正向规划的 `--misses` 和 `--max-count` 互斥。命令行沿用 13/40 的示例固定展示率，使用先导下界时必须传入 `--pilot 13/40`。Julia 接口默认假定所有题都展示候选。

```julia
using LifeAI

b = continuation_shortlist_budget(264, 13, 40)
@assert b.status == :ready && b.shortlists == 46 && b.miss_budget == 1
@assert b.observed_shortlists == 76 && b.observed_miss_budget == 3
@assert b.upper_miss <= b.max_miss && b.probability >= b.assurance
@assert plan_continuation_shortlist_audit(b.miss_budget, 13, 40).questions == 264
@assert continuation_shortlist_budget(263, 13, 40).miss_budget == 0
```

也可直接调用 `continuation_shortlist_budget(264, previous_audit)`。它沿用审核拦截前的展示计数、遗漏率上限和置信水平。用 `pilot_confidence` 单独指定展示率下界的置信水平。

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_shortlist_budget.jl)覆盖相邻题数、概率恰好相等和十亿题预算。[独立枚举](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter219_qwen3_shortlist_budget/stress_shortlist_budget.jl)对小样本逐项计算精确有理数概率，核对候选份数和允许遗漏次数是否同时取到最大值。
