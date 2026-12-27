# Chapter 230 — 知道边界后，路径怎么变

[Episode 08](README.md) · [观测记录](../../../src/agent/gridworld_exploration.jl) · [搜索边界](../../../src/agent/gridworld_detour.jl) · [重试](../../../src/agent/gridworld_retries.jl) · [回放](../../../scripts/compare_gridworld_bounds.jl) · [对照](../../../benchmarks/gridworld_bounds.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter230_gridworld_bounds/test_gridworld_bounds.jl)

起点在 (2,1)，终点在 (4,1)。向南走一步后，智能体知道 (3,1) 和 (3,2) 都是墙。地图有多高，直接影响它能得出什么结论。

```julia
using LifeAI

spec = GridWorldSpec(; id="barrier", width=4, height=2, start=(2,1), goal=(4,1),
                     walls=[(3,1),(3,2)], max_actions=12)
hidden = run_gridworld_retries(spec; strategy=:tradeoff, max_attempts=1)
bounded = run_gridworld_retries(spec; strategy=:tradeoff, known_size=(4,2))
@assert hidden.status === :unreachable && hidden.verified_outcomes == 2
@assert bounded.status === bounded.restart_plan.status === :unreachable
@assert only(bounded.attempts).path == [(2,1),(2,2)]
@assert bounded.verified_outcomes == 1
```

只知道坐标从 1 开始时，(1,3) 还没有被观测。规划器仍可设想沿第一列往南绕过墙。它多走一步到 (1,2)，确认南面没有出口后才停下。明确只有两行时，两堵墙已经从上到下截断地图。重试回到起点也无法穿过它们。

## 尺寸从哪里来

`GridWorldExplorer`、`run_gridworld_guided_exploration` 和 `run_gridworld_retries` 都接受 `known_size=(宽, 高)`。默认 `nothing` 保留原来的信息条件。只在任务公开尺寸时提供这个参数。终点坐标不代表地图的右下角。

- 直接创建探索器时，调用方负责提供可信尺寸。探索器检查位置、终点和已报告的合法出口是否在界内。遇到矛盾时先拒绝整条观测，保留此前的状态。仅凭局部观测无法验证所有未见边界。
- 两个运行入口把传入的尺寸和任务规格核对后，再交给规划器。规划器仍然看不到墙表。当前尝试、历史记忆、探路和重启判断共用同一组边界。
- 前瞻规划排除越界的待观察格。绕行、步数权衡和探路共用一个搜索矩形。先在已知区域与终点外保留一格，再按公开尺寸裁剪。不会为整张地图分配空间。65,536 格的搜索上限保持不变。
- 前沿策略只扩展确认过的出口，继续用曼哈顿距离估计余程。它可能在其他策略已经判定不可达时继续探索。

## 重新检查上一章的失败案例

[上一章](chapter229_gridworld_scout.md)的种子 2290820、2290821 共 6,000 张图。尺寸未知时，从第二次起切换到绕行，相比始终权衡，多完成 4 张，也失去 10 张。保留切换策略并公开尺寸后，其中 6 张重新完成。地图 1086 就是一个例子。代价从 28 步增至 31 步，第三次尝试到达终点。

这张图的分歧发生在第三次尝试的第 4 步之后。两边都站在 (5,1)，都估计至少还要走 12 步。尺寸未知时，向东有 24 条乐观最短路线，向南有 20 条。确定地图只有 8 × 8 后，向东的 24 条路线全部越界，向南还剩 10 条。只看距离下界会错过这个差别。

另用种子 2300818、2300819 生成 6,000 张新图。每个种子按 10%、25%、40% 三档独立放墙，每档 1,000 张。地图为 8 × 8，起点 (1,1)，终点 (8,8)，起终点始终开放。每次最多 18 步，共三次机会，`scout_steps=18`，首轮都是 `:tradeoff`。每种设置从空白记录开始。执行后再从终点做广度优先搜索，独立判断可行性。

| 组别 | 重试策略 | 18 步可达 | 成功数，尺寸未知 → 公开 | 总尝试次数 | 总动作数 | 更多动作的地图 |
|---|---|---:|---:|---:|---:|---:|
| 上章 | 改用绕行 | 3,819 | 3,806 → 3,815 | 8,133 → 7,461 | 88,606 → 82,105 | 23 |
| 新图 | 改用绕行 | 3,808 | 3,801 → 3,803 | 8,152 → 7,451 | 87,978 → 81,270 | 16 |
| 上章 | 始终权衡 | 3,819 | 3,812 → 3,819 | 8,179 → 7,492 | 89,528 → 82,263 | 20 |
| 新图 | 始终权衡 | 3,808 | 3,803 → 3,806 | 8,182 → 7,472 | 88,892 → 81,432 | 16 |

固定重试策略比较，公开尺寸没有使原先成功的任务失败。两种策略的首轮成功数都保持在 6,909。始终权衡时，总动作少了 14,725 步（8.25%），其中 1,235 张图少走，36 张多走。改用绕行时少了 13,209 步（7.48%），其中 1,198 张少走，39 张多走。动作总数包含成功和失败的所有尝试，提前判定不可达也能节约动作。

尺寸公开后，两种策略仍各有所长。改用绕行在新图上多完成 2 张，也失去 5 张。新图 1419（种子 2300819）上只有切换策略能到达。上章地图 1497（种子 2290821）上只有始终权衡能到达。上章地图 2371（种子 2290820）中切换策略的两边都成功，公开尺寸后却多用 3 步。以上数字只适用于这批地图和预算。

## 复现并查看分歧

```sh
julia --project=. scripts/compare_gridworld_bounds.jl --html > bounds.html
julia --project=. scripts/compare_gridworld_bounds.jl --json > bounds.json
julia --project=. benchmarks/gridworld_bounds.jl
julia --project=. benchmarks/gridworld_bounds.jl --held-out
julia --project=. benchmarks/gridworld_bounds.jl --constant
julia --project=. benchmarks/gridworld_bounds.jl --constant --held-out
```

打开离线页面，选择地图和重试策略。滑块按尝试次数和步数对齐两条轨迹。一边先结束时保留最后一帧。“首次分歧”先比较动作和状态，如果它们都相同，再找距离下界的差别。底部显示整场统计，两个网格只累积当时已经出现的局部观测。右侧和下方各多画一格，便于观察边界信息。

基准默认从第二次尝试起改用绕行，`--constant` 让每次尝试都权衡步数和未知格，`--held-out` 选择新图。`gained` 和 `lost` 只比较同一种策略下是否公开尺寸。默认组的 `switch_lost` 和 `recovered` 追踪上一章那类退步。固定策略组的 `switch_gain` 和 `switch_loss` 比较尺寸公开时，换成绕行后增加和失去的成功案例。
