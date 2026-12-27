# Chapter 218 — 用先导样本估计展示率下界

[Episode 10](README.md) · [规划接口](../../../src/eval/shortlist_planning.jl) · [二项分布计算](../../../src/eval/continuation_statistics.jl) · [离线命令](../../../scripts/plan_shortlist_audit.jl)

[第 217 章](chapter217_qwen3_shortlist_planning.md)按固定的 32.5% 展示率规划审核。这个数字来自[第 216 章](chapter216_qwen3_shortlist_audit.md)的 40 道题，只有 13 道题会展示候选。换一组题，展示率未必还能达到 32.5%。

**按 1 次遗漏规划时，直接用观测值需要 164 道新题，按展示率的 95% 单侧下界则需要 264 道。** 两种方案都要收集至少 46 份候选。假设实际展示率恰好在下界，164 题收齐的概率约为 1.20%，264 题约为 90.19%。

## 从先导样本到新题预算

先固定模型与展示规则。令先导样本共 N 道题，其中 H 道题会展示候选。分母包括自动作答和无提示复核的题。若之前审核未通过，H 仍按审核拦截前的规则统计。

1. 用单侧 Clopper–Pearson 下界估计展示率。H 大于零时，求满足 `P(Binomial(N, q) < H) ≥ pilot_confidence` 的最大 q。13 / 40 的观测值为 32.5%，95% 单侧下界约为 20.41%。
2. 在给定遗漏次数下，求通过单侧遗漏率审核所需的最少候选份数。保持遗漏率上限 10% 和审核置信水平 95%。
3. 按下界 q 规划，求收齐这些候选的概率至少为 90% 所需的最少新题数。另算一遍使用观测值时的题数，便于比较。

| 规划遗漏次数 | 最少候选份数 | 按观测值准备 | 按下界准备 | 下界处的收齐概率 |
|---:|---:|---:|---:|---:|
| 0 | 29 | 107 | 173 | 90.31% |
| 1 | 46 | 164 | 264 | 90.19% |
| 2 | 61 | 213 | 343 | 90.05% |
| 3 | 76 | 263 | 422 | 90.22% |

三个参数分别描述展示率下界的置信水平、审核遗漏率上界的置信水平和给定展示率下的收齐概率。它们都不能预测实际遗漏次数。两个 95% 也不能直接解释为联合 95% 的保证。这里假设题目独立同分布，展示规则固定。如果用先导题选择模型或改变展示规则，应另外收集独立的先导样本。新题预算不包含先导题。按预定题数采集完毕后，用实际展示数和遗漏数审核一次。

## 离线复现

下列命令使用同一份统计代码，只加载 JSON3 和 SpecialFunctions，无需模型权重。省略 `--misses` 时比较 0 至 3 次遗漏。保留原有的固定展示率模式和输出列。

```sh
julia --project=. scripts/plan_shortlist_audit.jl --pilot 13/40 --html > pilot.html
julia --project=. scripts/plan_shortlist_audit.jl --pilot 13/40 --csv > pilot.csv
julia --project=. scripts/plan_shortlist_audit.jl --pilot 13/40 --misses 1 --pilot-confidence 0.95 --json
julia --project=. scripts/plan_shortlist_audit.jl --shortlist-rate 0.325 --misses 1
```

必须保留实际计数。13 / 40 和 130 / 400 观测值相同，后者的不确定性较小。`--pilot` 与 `--shortlist-rate` 互斥，`--pilot-confidence` 仅用于先导样本，取值严格介于 0 与 1 之间。

```julia
using LifeAI

p = plan_continuation_shortlist_audit(1, 13, 40; pilot_confidence=0.95)
@assert p.status == :ready
@assert p.required_shortlists == 46 && p.questions == 264
@assert p.observed_questions == 164 && p.observed_rate == 13/40
@assert p.shortlist_rate ≈ 0.2041340957960025
@assert p.probability >= p.assurance

# 用仓库冻结的 Qwen3-0.6B 分数复现先导计数。
include("scripts/mmlu_shortlist_audit.jl")
pilot = MMLUShortlistAudit.evaluate().audit
@assert !pilot.passed && plan_continuation_shortlist_audit(1, pilot) == p
```

传入 `ContinuationShortlistAudit` 时，沿用其遗漏率上限和审核置信水平。先导置信水平默认仍为 95%。可显式覆盖这些参数。没有展示过候选时，下界为零，无法给出有限题数。即使先导题全部展示，有限样本的下界仍小于 1。若题数超过 `max_count`，已算出的候选份数和观测值方案仍会保留。

## 如何验证临界值

直接反演展示次数的左尾，可以避免从 1 减去一个已经舍入到 1 的数。小样本靠近临界值时用有理数复核等号。规划所需候选份数时，先在固定遗漏率上限处比较二项尾概率，再用审核函数验证该份数能通过、少一份不能通过。若数值舍入导致两者意见不同，回到审核函数做完整搜索。

用 Julia 1.12.6 在 Zen 4 主机上交替测量 51 次固定展示率规划。每次依次计算 0 至 3 次遗漏，展示率固定为 13 / 40。预热后，累计分配量的中位数从 `b6148dd` 的 4,066,992 字节降至 939,616 字节。两版每项结果一致。该对照仅测固定展示率模式，不含额外估算先导下界的开销。可以在两版环境中分别运行以下代码。

```julia
using LifeAI
using Statistics: median

run_plans() = [plan_continuation_shortlist_audit(m; shortlist_rate=13/40) for m in 0:3]
@assert [p.questions for p in run_plans()] == [107, 164, 213, 263]
median([@allocated(run_plans()) for _ in 1:51])
```

[接口回归](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_shortlist_planning.jl)覆盖极小展示概率、临界值两侧的浮点数和预算不足。[独立验证](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter218_qwen3_shortlist_pilot/stress_shortlist_pilot.jl)用有理数求和枚举先导结果，检查下界覆盖率和新题数的最小性。

```sh
julia --project=. test/episodes/episode07*/chapter37*/test_plan_shortlist_audit.jl
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_shortlist_planning.jl
julia --project=. -O0 test/episodes/episode10*/chapter218*/stress_shortlist_pilot.jl
```
