# Chapter 221 — 没有历史路线时，怎样绕开死路

[Episode 08](README.md) · [探索器](../../../src/agent/gridworld_exploration.jl) · [回放脚本](../../../scripts/explore_gridworld.jl) · [穷举基准](../../../benchmarks/gridworld_exploration.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter221_gridworld_exploration/test_gridworld_exploration.jl)

第 220 章能沿成功记录中的边找路。第一次来到一张地图时，智能体还没有这些记录。本章从第 40 章的完整局部观测开始，走一步、看一步。**8 个原任务全部到达，44 步都通过安全审计。** 这是静态模拟器上的确定性策略，未加载语言模型，也没有向记忆库写入探索结果。

## 从岔路回放开始

```sh
julia --project=. scripts/explore_gridworld.jl --html > exploration.html
julia --project=. scripts/explore_gridworld.jl --json > exploration.json
julia --project=. benchmarks/gridworld_exploration.jl
```

离线打开 HTML，拖动滑块即可看到每一步之前的已知信息。坐标从左上角的 (1, 1) 开始，向东和向南分别增加 x 和 y。格子总数仅供读者定位，问号代表尚未看到的地点。脚本把第 40 章原题放在 `trials`，三个额外示例放在 `examples`，两组单独统计。

岔路示例从 (1, 2) 出发，目标在 (5, 2)。向东有墙，向北和向南的预计步数相同，按方向顺序先向北走。第二步走到 (2, 1) 才看到前方的墙。此时唯一出口指向刚刚走过的格子。策略会重新估算绕行代价。

| 场景 | 观察到的情况 | 决策 |
|---|---|---|
| 岔路，预算 12 步 | 走完 2 步后还剩 10 步，至少还需 8 步 | 向西折返，从下方通过，共用 10 步 |
| 同一岔路，预算 8 步 | 走完 2 步后只剩 6 步，至少还需 8 步 | 停止行动，保留 6 步 |
| 隔墙，预算 16 步 | 起点一侧 6 个格子全部走过，没有通往新格子的出口 | 报告目标不可达 |

已知全图时，岔路从起点往南只要 6 步就能到达目标。在第二个示例中，初始预算足够完成这条最短路线。探索上方死路消耗了绕行机会。局部决策无法保证在紧预算下完成所有可达任务。

## 策略能看到什么

`GridWorldExplorer` 只接收初始观测、用于核对状态的规格摘要和实际发生的转移。策略没有地图尺寸、隐藏墙体、环境实例或最短路线。每次接收完整观测后，记录四个邻格的通行情况。回合结束时环境将合法方向清空，探索器会保留此前看到的通路。

1. 从当前位置开始，在走过的格子上做广度优先搜索。每个可达且尚未走过的相邻空格都是一个探索点。
2. 到达每个探索点的已知最短步数，加上它到目标的曼哈顿距离，得到一项估计。任何通向目标的路线都得先进入某个新格子，后半段也不可能比曼哈顿距离短，因此最小估计是总步数的下界。
3. 优先选择估计最小的探索点。并列时选择离目标更近的点，再按广度优先搜索的北、东、南、西顺序决定。每次只提议一个合法动作，收到实际结果后重新规划。

`:ready` 提供一个 `action`。`:insufficient_budget` 表示连步数下界都超过预算，`:unreachable` 表示已经走完可达区域。`:succeeded` 和 `:exhausted` 分别表示到达目标和回合失败结束。后四种状态的 `action` 均为 `nothing`。

## 在单个回合内使用

```julia
using LifeAI

spec = GridWorldSpec(; id="example", width=5, height=3, start=(1, 2), goal=(5, 2),
                     walls=[(2, 2), (3, 2), (4, 2), (3, 1)], max_actions=12)
adapter = SafeEnvironmentAdapter(GridWorldEnvironment(spec))
initial = observe_agent_environment(adapter)
explorer = GridWorldExplorer(initial; spec_sha256=gridworld_spec_fingerprint(spec))
while true
    plan = plan_gridworld_exploration(explorer)
    plan.status === :ready || break
    observed = observe_agent_environment(adapter)
    @assert observed.state_sha256 == plan.state_sha256
    transition = step_agent_environment!(adapter, plan.action;
        idempotency_key="explore-$(observed.step + 1)")
    update_gridworld_explorer!(explorer, transition)
end
@assert plan_gridworld_exploration(explorer).status === :succeeded
@assert verify_safe_adapter_audit(safe_adapter_audit_payload(adapter)).verified_outcomes == 10
```

如果外部控制器选择了其他动作，也应把实际发生的转移按顺序交给同一个探索器。受阻动作照样消耗预算。重复、跳步、摘要不符以及与先前观测矛盾的通行信息都会在写入前被拒绝。摘要用于核对历史一致性，传感器本身需要可信。此方法只适用于静态、相邻格可逆的 GridWorld。

## 每一种 3×3 地图都试一遍

对 9 个起点、8 个不同终点和其余 7 个格子的所有墙体组合，共运行 9 × 8 × 128 = 9,216 个回合，单回合上限 64 步。每次探索结束后，才从目标格反向做广度优先搜索，核对当时的真实最短距离。穷举脚本直接运行模拟器并断言每步合法，独立于上面通过安全适配器进行的示例回放。

| 指标 | 结果 |
|---|---:|
| 移动合法 | 15,736 / 15,736 |
| 可达任务中步数下界未超过真实最短距离 | 12,664 / 12,664 |
| 可达且成功 | 6,792 / 6,792 |
| 正确报告不可达 | 2,424 / 2,424 |
| 成功且达到全图最短步数 | 6,672 / 6,792 |
| 成功且最多多走两步 | 6,780 / 6,792 |
| 成功任务总步数 | 12,664，最短路线合计 12,400 |
| 单个成功任务最多多走 | 4 步 |

这些数字覆盖指定大小、预算和移动规则的全部组合。它们无法预测更大地图、单向边、动态障碍或真实设备的表现。
