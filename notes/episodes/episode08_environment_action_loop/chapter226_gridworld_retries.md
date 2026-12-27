# Chapter 226 — 走进死路后，还记得什么？

[Episode 08](README.md) · [重试](../../../src/agent/gridworld_retries.jl) · [执行器](../../../src/agent/gridworld_navigation.jl) · [回放](../../../scripts/retry_gridworld.jl) · [穷举对照](../../../benchmarks/gridworld_retries.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter226_gridworld_retries/test_gridworld_retries.jl)

每次只允许走 6 步。第一次往北，走 1 步就发现前方不通。回到起点后，如果忘掉刚才的观测，确定性的策略会原样重走。保留这个路口的出口后，第二次可以直接向南。又走了 4 步，发现第二处死路。第三次在同一个岔路口改向东走，6 步到达。**成功的一次用了 6 步，解决任务一共用了 11 步。**

从仓库根目录生成离线回放。切换“两处岔路”和“两路封闭”，第二次向南之前能看到的信息完全相同。在“第四次”中把上限从 3 改成 4，可以看到之前的三次尝试如何排除向东的路线。

```sh
julia --project=. scripts/retry_gridworld.jl --html > retries.html
julia --project=. scripts/retry_gridworld.jl --json > retries.json
```

## 在同一张静态地图上重新出发

```julia
using LifeAI

spec = GridWorldSpec(; id="fork", width=5, height=3, start=(1, 2), goal=(5, 2),
                     walls=[(2, 1), (2, 2), (4, 2)], max_actions=6)
run = run_gridworld_retries(spec; max_attempts=3)
@assert run.success && run.verified_outcomes == 11
@assert [verify_safe_adapter_audit(a.audit).verified_outcomes for a in run.attempts] == [1, 4, 6]
@assert [a.prior_views for a in run.attempts] == [0, 2, 6]
@assert run.views[2].position == (1, 1) && run.views[2].source_step == 1
@assert first(run.attempts[2].frames).action.value == "south"
```

- `max_attempts` 包含第一次，默认 3。每次用新的模拟器和安全执行器，从同一起点重新获得 `spec.max_actions` 步。没有重置调用者的环境，也没有修改长期记忆的写入策略。
- 第一次沿用[第 221 章](chapter221_gridworld_exploration.md)的局部探索。后续沿用[第 224 章](chapter224_gridworld_guidance.md)的出口观测规划，按已知路程加剩余曼哈顿距离选择路口。各次始终使用同一决策规则，规划器看不到整张地图。
- 只保存本次调用中已核验的非终止观测，包括因剩余步数不足而停止时看到的最后一个路口。终止观测不提供出口，不能从中推断四周都是墙。每个位置保留第一次看到的记录，`attempt` 从 1 开始，`source_step` 从 0 开始。
- 每次出发只使用 `views` 的前 `prior_views` 条旧记录。每一帧的 `view_index` 可以指向这些记录，当前尝试亲自走过的位置优先使用本次观测。重新出发时，`visited_cells` 从 1 开始。

## 哪些情况应该停止

单次失败后，`restart_plan` 从起点按完整预算重新计算。如果当前路线还有机会，沿已知路段每走一步，原候选所需步数就少一步。只要没有新观测，下一步仍有预算内的候选。一次重试要么到达目标，要么至少看到一个先前没有看过的路口。

| 整体状态 | 含义 |
|---|---|
| `:succeeded` | 已到达，`restart_plan` 为 `nothing` |
| `:unreachable` | 从起点出发没有可继续探索的路口，目标不连通 |
| `:insufficient_budget` | 即使从起点重新出发，步数下界也超过单次预算 |
| `:attempt_limit` | 起点仍有预算内的候选，已经用完允许的次数，尚不能判断能否到达 |

## 多给两次机会的成本

```sh
julia --project=. benchmarks/gridworld_retries.jl
julia --project=. benchmarks/gridworld_retries.jl --continuous
```

每组只固定起点和终点，穷举其他格子的全部墙体组合。新任务先执行，再用全图反向广度优先搜索判断单次预算内能否到达。下表“第几次”只统计首次到达。“连续”允许一次走完三倍步数，不回到起点。若每次重置都清空观测，路径与第一次完全相同。

| 地图和端点 | 单次预算 | 布局数 | 单次预算内可达 | 第一次 | 第二次 | 第三次 | 最多三次合计 | 连续到达 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 5×3，(1, 2) → (5, 2) | 6 | 8,192 | 2,118 | 1,872 | 233 | 13 | 2,118 | 2,136 |
| 5×3，(1, 2) → (5, 2) | 8 | 8,192 | 2,136 | 2,036 | 98 | 2 | 2,136 | 2,136 |
| 5×3，(1, 1) → (5, 3) | 6 | 8,192 | 1,607 | 1,408 | 199 | 0 | 1,607 | 1,632 |
| 5×3，(1, 1) → (5, 3) | 8 | 8,192 | 1,631 | 1,580 | 47 | 4 | 1,631 | 1,632 |
| 4×4，(1, 1) → (4, 4) | 6 | 16,384 | 3,828 | 2,688 | 1,087 | 50 | 3,825 | 3,828 |
| 合计 | | 49,152 | 11,320 | 9,584 | 1,664 | 69 | 11,317 | 11,364 |

- 49,152 个对照条件中，同一布局可能按不同预算计入两次。额外 18,149 次尝试多完成了 1,733 个任务。包含失败尝试在内，总移动从 125,264 步增至 170,322 步，多走 45,058 步。
- 达到次数上限的有 714 个条件，其中 3 个在单次预算内可达，都在第四次成功。另有 35,871 个确定不连通，1,250 个从起点出发的步数下界超过预算。
- 如果允许把三次的预算连起来使用，连续探索走了 184,042 步，多完成 47 个任务。其中 44 个的最短路超过了单次预算。重试适合每次行动有硬上限且允许重新出发的场景。这里没有计入模拟器重置成本，结果不代表实体设备或动态地图的表现。
