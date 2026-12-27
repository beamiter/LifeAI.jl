# Chapter 231 — 看不见边界，先走哪边？

[Episode 08](README.md) · [范围判断](../../../src/agent/gridworld_interior.jl) · [重试](../../../src/agent/gridworld_retries.jl) · [回放](../../../scripts/compare_gridworld_interior.jl) · [对照](../../../benchmarks/gridworld_interior.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter231_gridworld_interior/test_gridworld_interior.jl)

[上一章](chapter230_gridworld_bounds.md)的地图 1086 在第三次尝试出现分歧。从 (5,1) 出发，向东有 24 条乐观最短路线，向南有 20 条。它们全长都是 12 步。若地图恰好是 8 × 8，向东的 24 条都会越界。但如果任务没有给出地图大小，智能体能做什么？

终点 (8,8) 本身已经证明地图至少有八列、八行。先在这块范围内找路，向南还有 10 条最短路线。下例的两次运行都只给规划器局部观测、目标和先前尝试的记录。

```julia
using LifeAI

spec = GridWorldSpec(; id="sample1086", width=8, height=8, start=(1,1), goal=(8,8),
    walls=[(7,1),(3,2),(4,2),(6,2),(7,2),(2,3),(7,3),(1,4),
           (3,4),(7,4),(1,5),(5,5),(6,6),(8,6),(7,7),(2,8)], max_actions=18)
settings = (; strategy=:tradeoff, retry_strategy=:detour, scout_steps=18)
base = run_gridworld_retries(spec; settings...)
trial = run_gridworld_retries(spec; settings..., prefer_interior=true)
@assert base.status === :attempt_limit && base.verified_outcomes == 28
@assert trial.success && trial.verified_outcomes == 31
frame = trial.attempts[3].frames[5]
@assert frame.position == (5,1) && frame.interior.extent == (8,8)
@assert frame.interior.original_direction == "east" && frame.action.value == "south"
@assert frame.lower_bound == frame.interior.lower_bound == 12
@assert only(frame.choices).routes == 10
```

## 什么时候放宽范围

`plan_gridworld_detour`、`plan_gridworld_tradeoff`、`run_gridworld_retries` 和 `run_gridworld_guided_exploration` 都接受 `prefer_interior=true`。默认关闭。它只作用于绕行和步数权衡策略，重启判断也采用本次重试的策略。若任务已经提供可信的 `known_size`，规划直接使用公开尺寸。

1. 用目标和所有已确认开放的格子求最大横、纵坐标，得到地图至少包含的矩形。已知开放的相邻出口也算。走不通的格子可能是墙，也可能已经在地图外，不据此扩张范围。
2. 先照常计算完整的乐观路线。原本无法出发时，保留停步或探路判断。可以出发时，再看矩形内是否有符合实际步数预算的路线。
3. 范围内有路就按原策略比较这些路线。否则采用完整搜索的动作。每走一步重新计算，观察到更远的开放出口时扩大矩形。

在隐藏尺寸且能发出动作的绕行或权衡决策中，`interior` 记录当时的矩形 `extent`、局部判断 `status`、局部最短距离 `lower_bound` 及原方向 `original_direction`。外层 `lower_bound` 始终来自完整搜索。`choices` 或 `options` 对应实际选用的搜索。大图退回前沿策略时不计算范围偏好。

例如，已有观测表明第 3 列从第 2 行到第 5 行都是墙，(2,6) 也走不通。从 (1,4) 到 (6,5)，如果地图向下延伸到第 7 行，绕过 (2,6) 可能只需 10 步。沿已确认的 6 × 5 范围从上方绕行需要 12 步。给 12 步时可以选上方。仅给 10 步时仍可试探下方，不能根据范围内没有短路就断定任务超出预算。这个例子使用可回放的历史任务，见上方测试。

## 可以省去的第二次搜索

设当前位置与目标的曼哈顿距离为 D。若它们中更靠右的点距矩形最右列还有 r 列，向右越出矩形后再回到目标至少要 D + 2 × (r + 1) 步。向下越界同理。两者的较小值给出所有外绕路线的长度下界。

如果绕行策略的最短距离，或权衡策略最后一档候选的长度，严格小于这个下界，所有入选路线都在矩形内。此时保留原候选和路线数。相等时仍要重新比较，地图 1086 就属于这种情况。两次搜索各自沿用原有资源限制。

## 终点在角落和内部的差异

复用上一章的 12,000 张 8 × 8 地图，再用种子 2310818 和 2310819 生成 6,000 张 10 × 10 地图。两组的起点都是 (1,1)，终点都是 (8,8)。每个种子在 10%、25%、40% 三种放墙概率下各取 1,000 张图，起终点保持开放。每次尝试 18 步，共三次机会，探路上限 18 步。两边均隐藏尺寸，首轮使用 `:tradeoff`，只改变是否优先选择矩形内的路线。

| 地图 | 重试策略 | 18 步可达 | 成功数，关闭 → 开启 | 新增成功 | 失去成功 | 累计动作 |
|---|---|---:|---:|---:|---:|---:|
| 8 × 8 | 始终权衡 | 7,627 | 7,615 → 7,625 | 10 | 0 | 178,420 → 178,195 |
| 8 × 8 | 改用绕行 | 7,627 | 7,607 → 7,618 | 11 | 0 | 176,584 → 176,716 |
| 10 × 10 | 始终权衡 | 4,121 | 4,093 → 4,089 | 2 | 6 | 88,994 → 88,839 |
| 10 × 10 | 改用绕行 | 4,121 | 4,080 → 4,082 | 13 | 11 | 88,212 → 88,399 |

两种设置下首轮成功数相同。表中的累计动作包含失败尝试。地图 1411（种子 2310818）在两种重试策略下都出现退步。第三次尝试走到 (3,3) 时，原策略向东，沿第 10 列绕行，恰好用满 18 步。优先内部路线时先向南再折返，多走两步，无法按时到达。因此保留原默认值。若任务明确公开边界，可以直接提供尺寸，避免为不存在的行列继续尝试。

## 复现

```sh
julia --project=. scripts/compare_gridworld_interior.jl --html > interior.html
julia --project=. scripts/compare_gridworld_interior.jl --json > interior.json
julia --project=. benchmarks/gridworld_interior.jl
julia --project=. benchmarks/gridworld_interior.jl --extended
```

离线页面的浅黄色表示已确认范围之外的未知格。两栏各自随观测更新。选择“首次分歧”比较方向或距离下界，选择“首次放宽”查看右侧何时重新采用完整搜索。基准的 `gained`、`lost` 分别统计新增和失去的成功案例，`changed` 统计实际路径有差别的地图。在两边首次尝试都已成功的地图上，两种重试设置复用相同的执行结果。
