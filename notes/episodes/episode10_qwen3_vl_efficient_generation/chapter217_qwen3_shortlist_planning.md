# Chapter 217 — 审核候选提示要准备多少道题

[Episode 10](README.md) · [规划接口](../../../src/eval/shortlist_planning.jl) · [遗漏率上界](../../../src/eval/continuation_margin_audit.jl) · [离线命令](../../../scripts/plan_shortlist_audit.jl) · [中文报告](../../../scripts/plan_shortlist_audit_report.jl)

[第 216 章](chapter216_qwen3_shortlist_audit.md)用 40 道题审核候选提示。其中只有 13 道题会展示候选，1 份候选漏掉了正确答案。即使 13 份全部命中，也无法在 95% 单侧置信水平下证明遗漏率不超过 10%。下一次独立审核应该事先准备多少道题？

**如果按 1 次遗漏做规划，至少要收集 46 份候选。** 假设每题独立、展示概率固定为 32.5%，准备 164 道题时，收齐 46 份候选的概率约为 90.46%。能否通过审核还要看实际遗漏了几次。

## 分两步确定样本量

第一步固定遗漏次数 m。沿用 [`audit_continuation_shortlists`](../../../src/eval/continuation_shortlist_audit.jl) 的单侧 Clopper–Pearson 上界，求上界不超过允许遗漏率时所需的最少候选份数 n。以 1 次遗漏为例，45 份候选的上界为 10.11%，46 份的上界为 9.90%。

第二步估算需要准备的题数。设每题展示提示的概率为 q，N 道题中会展示的候选份数 X 服从二项分布。求使 `P(X ≥ n) ≥ assurance` 的最小 N。这里的展示率分母是全部题，包括自动作答和无提示复核的题。

如果只用 46 除以 32.5% 再向上取整，会得到 142 道题。虽然预期能获得 46.15 份候选，收齐 46 份的概率只有 54.22%。即使准备 163 题，收齐概率也只有 89.55%，还没有达到 90% 的目标。

| 规划时的遗漏次数 | 至少需要的候选份数 | 此时遗漏率上界 | 至少准备的题数 | 收齐概率 |
|---:|---:|---:|---:|---:|
| 0 | 29 | 9.81% | 107 | 90.40% |
| 1 | 46 | 9.90% | 164 | 90.46% |
| 2 | 61 | 9.96% | 213 | 90.01% |
| 3 | 76 | 9.89% | 263 | 90.65% |

表中固定遗漏率上限为 10%，单侧置信水平为 95%，展示率为 32.5%，目标收齐概率为 90%。表里的题数只用于候选审核组。选择作答门槛、审核自动作答、校准候选集合和最后评估仍要另外准备独立的题组。

## 展示率变了会怎样

32.5% 来自上章 13 / 40 的观测，只是本章采用的一种规划假设。上章五轮中，最低有 10 / 40 题展示提示，最高有 19 / 40 题。假设仍按 1 次遗漏规划，比较这三个展示率。

| 假设展示率 | 至少准备的题数 | 收齐 46 份候选的概率 |
|---:|---:|---:|
| 25.0% | 215 | 90.48% |
| 32.5% | 164 | 90.46% |
| 47.5% | 110 | 90.16% |

这三个数都没有计入估算展示率本身的不确定性。题目来源、模型或提示规则变化时，实际展示率也会变化。可以用独立试点数据估算展示率，或代入偏保守的假设比较预算。

采集前应固定题数、模型、规则和审核参数。采集完成后用实际展示份数和遗漏数审核一次。即使少于规划的份数，也保留这次结果。反复加题直到通过会改变原来的统计假设。

## 离线运行

在仓库根目录运行，无需模型权重或题目文件。默认计算 0 至 3 次遗漏四种情形。`--misses` 可指定其中一种或其他非负整数。

```sh
julia --project=. scripts/plan_shortlist_audit.jl
julia --project=. scripts/plan_shortlist_audit.jl --html > plan.html
julia --project=. scripts/plan_shortlist_audit.jl --csv > plan.csv
julia --project=. scripts/plan_shortlist_audit.jl --misses 1 --max-miss 0.1 \
    --confidence 0.95 --shortlist-rate 0.325 --assurance 0.9 --json
```

JSON 始终输出数组，CSV 的每行对应一种遗漏次数。未能算出的值在 JSON 中写为 `null`，CSV 中留空。命令行默认用上一章的 32.5% 作为演示值。Julia 接口默认用 100%，便于只计算所需的候选份数。实际规划时建议显式传入展示率。

```julia
using LifeAI

p = plan_continuation_shortlist_audit(1; shortlist_rate=13/40)
@assert p.status == :ready
@assert p.required_shortlists == 46 && p.questions == 164
@assert p.upper_miss <= p.max_miss
@assert p.probability >= p.assurance

limited = plan_continuation_shortlist_audit(1; shortlist_rate=13/40, max_count=163)
@assert limited.status == :limit && limited.required_shortlists == 46
@assert isnothing(limited.questions)
```

| `status` | 含义 |
|---|---|
| `ready` | 两步都找到满足条件的最小值 |
| `impossible` | 允许遗漏率为零，有限样本的置信上界无法降到零 |
| `no_shortlists` | 假设展示率为零，无法收集到候选 |
| `unattainable` | 展示率低于 100%，有限题数无法保证一定收齐 |
| `limit` | 至少一步超过搜索上限。若第一步已完成，仍返回所需候选份数和遗漏率上界 |

`max_count` 同时限制两步搜索，默认 1,000,000，最大 1,000,000,000。`max_miss` 与 `shortlist_rate` 取值从 0 到 1，含两端。`confidence` 必须严格介于 0 和 1 之间。`assurance` 必须大于 0 且不超过 1。

## 数值与复现

两步搜索都先扩大区间，再用二分查找第一个达标的整数。审核和规划共用二项尾概率比较。在小样本接近阈值时，用整数求和核对等号，避免舍入误差多算一道题。例如，展示率为 50% 时，三题中收集到至少一份候选的概率恰好为 87.5%。目标为 87.5% 时三题足够，目标提高一个浮点单位后需要四题。

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_shortlist_planning.jl)把规划结果代回实际审核，并用少一份的样本核对边界。[脚本测试](../../../test/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_plan_shortlist_audit.jl)覆盖参数和导出。[压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter217_qwen3_shortlist_planning/stress_shortlist_planning.jl)独立求和二项概率，验证两步的最小性。

```sh
julia --project=. -O0 test/episodes/episode02*/chapter09*/test_shortlist_planning.jl
julia --project=. -O0 test/episodes/episode07*/chapter37*/test_plan_shortlist_audit.jl
julia --project=. -O0 test/episodes/episode10*/chapter217*/stress_shortlist_planning.jl
```
