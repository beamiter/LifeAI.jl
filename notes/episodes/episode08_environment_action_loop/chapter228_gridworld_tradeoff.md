# Chapter 228 — 多走几步，能少猜几格？

[Episode 08](README.md) · [规划器](../../../src/agent/gridworld_tradeoff.jl) · [回放](../../../scripts/compare_gridworld_tradeoff.jl) · [已知通道实验](../../../benchmarks/gridworld_survey.jl) · [随机地图](../../../benchmarks/gridworld_tradeoff.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter228_gridworld_tradeoff/test_gridworld_tradeoff.jl)

从左上角去右上角，最多走 10 步。直行只需 6 步，却要穿过 4 个未知格。下方通道需要 10 步，每一格都已确认可走。此前两次沿下方通道的勘察只看见相邻出口，无法判断上面的近路是否畅通。

```sh
julia --project=. scripts/compare_gridworld_tradeoff.jl --html > tradeoff.html
julia --project=. scripts/compare_gridworld_tradeoff.jl --json > tradeoff.json
```

打开页面，比较“近路被挡”和“近路畅通”。左侧运行[第 227 章](chapter227_gridworld_detour.md)的 `:detour`，右侧运行新的 `:tradeoff`。把每个未知格的代价设为 1，直行和绕行的得分都是 10。右侧选择未知格更少的下方通道。若直路没有障碍，这个决定就多花了 4 步。页面中的每档代价都对应一次从起点开始的独立执行。

## 怎样读一次决策

```julia
using LifeAI

spec = GridWorldSpec(; id="sample558", width=8, height=8, start=(1,1), goal=(8,8),
    walls=[(2,5),(2,7),(2,8),(3,2),(3,6),(4,2),(4,3),(4,6),(4,8),
           (5,6),(6,5),(6,7),(7,2),(7,4),(7,8),(8,1),(8,6)], max_actions=18)
run = run_gridworld_retries(spec; strategy=:tradeoff, unknown_cost=1)
f = first(run.attempts[3].frames)
@assert [(o.steps, o.unknown) for o in f.options] == [(14,11), (16,6), (18,3)]
@assert f.lower_bound == 14 && f.chosen.steps == 18
@assert run.success && run.verified_outcomes == 41
```

单步调用 `plan_gridworld_tradeoff(explorer; unknown_cost=1)`。历史观测探索和重试入口都接受 `strategy=:tradeoff`，原来的默认策略仍为 `:frontier`。只有新策略接受非负整数 `unknown_cost`。

- `options` 按步数递增，未知格数严格递减。每一项都在当前剩余步数内。每对步数和未知格数只保留支持路线最多的第一步，`routes` 只数以该方向开头、符合这对数值的路线。计数在比较前饱和到 `typemax(Int)`，平手时按北、东、南、西排序。
- `chosen` 最小化 `steps + unknown_cost * unknown`。同分时选未知格较少的路线。即使代价为 0，平手规则仍与 `:detour` 不同。只有 `steps` 消耗动作预算。乐观距离下界 `lower_bound` 用于判断预算是否足够。
- 只派发当前观测确认合法的第一步，再按新观测重算。若存在预算内全程已知的路线，令代价至少等于单次预算，就会优先选全程已知的路线。这条结论限于观测可靠的静态地图和未触发回退的规划。
- 从终点反向逐层搜索。到同一格时，更长的后缀必须经过更少的未知格才值得保留。否则用较短后缀替换就能同时满足两项要求。任何环都可以去掉。沿用上一章的一格外圈，越界再折返只会经过额外未知格。矩形超过 65,536 格或需扩展超过 262,144 个标签时，丢弃不完整结果，转用上一章的策略。此时 `options` 和 `chosen` 为空值，`method` 显示实际采用的 `:detour` 或 `:frontier`。

## 有已知备用路线时

```sh
julia --project=. benchmarks/gridworld_survey.jl
```

在 7×3 地图上，底行畅通，左右两列畅通，(2,1) 可走。穷举顶行其余 4 个位置和中行 5 个位置的所有墙体组合。每张图先独立记录底行东西两次行走，重新加载日志，再以同一份上下文分别执行三种策略，每次最多 10 步。

| 策略 | 成功 / 512 | 相对绕行新增成功 | 失去成功 | 总移动 |
|---|---:|---:|---:|---:|
| 上一章绕行 | 260 | — | — | 2,878 |
| 未知格代价 1 | 500 | 241 | 1 | 4,972 |
| 未知格代价 10 | 512 | 252 | 0 | 5,086 |

总移动包含失败尝试，未计两次共用的勘察。提前放弃会减少移动。代价 1 仍可能接受有风险的近路。例如只有 (6,1)、(6,2) 是墙时，它走了 6 步后发现预算不足，另外两种策略均用 10 步到达。

## 从空白记忆重试时

```sh
julia --project=. benchmarks/gridworld_tradeoff.jl
julia --project=. benchmarks/gridworld_tradeoff.jl --held-out
```

沿用 8×8、起点 (1,1)、终点 (8,8)、每次 18 步、最多三次。墙体概率分别为 10%、25%、40%。按 Julia 1.12.6 的 Xoshiro 顺序先生成全部布局，运行完两种策略后用完整地图核算可达性。下表左列为上一章绕行，右列为新策略，未知格代价 1。

| 样本 | 预算内可达 | 首次到达 | 三次内到达 | 新增 / 失去 | 总移动 |
|---|---:|---:|---:|---:|---:|
| 原有 1,500 张，种子 2270818 | 951 | 855 / 855 | 950 / 951 | 1 / 0 | 21,912 / 22,050 |
| 新增 6,000 张，种子 2280818、2280819 各 3,000 张 | 3,773 | 3,452 / 3,460 | 3,770 / 3,768 | 2 / 4 | 87,951 / 88,744 |

设计策略时看过原有样本。第 558 张图上，上一章的绕行策略三次失败，新策略第三次完成，原始 `:frontier` 首次就成功。新样本中有反例，种子 2280818 的第 1,631 张图上，绕行策略第三次到达，新策略用完三次仍未到达。没有已知通道时，偏好少走未知格可能反复经过旧路。新样本首轮净增 8 次成功，三次内反而少完成 2 张，累计多走 793 步。不能从已知通道实验推断它在陌生地图上也会提高成功率。
