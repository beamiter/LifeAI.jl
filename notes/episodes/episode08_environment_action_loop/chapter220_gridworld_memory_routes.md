# Chapter 220 — 用已验证的记忆路线纠偏

[Episode 08](README.md) · [路线规划](../../../src/agent/gridworld_memory_route.jl) · [离线回放](../../../scripts/replay_gridworld_memory_routes.jl) · [回归测试](../../../test/episodes/episode08_environment_action_loop/chapter220_gridworld_memory_routes/test_gridworld_memory_routes.jl)

[第 42 章](chapter42_environment_event_memory.md)的 `memory_retrieved` 组中，8 道题都检索到了对应的成功记录，Qwen3-8B 完成了 7 道。最后一题 `grid/08` 的记录写着向西 4 步，再向北 4 步。模型向西走到左下角后，又向西尝试了 12 次。这 12 次都没有改变位置，却用完了动作预算。

**这次从起点直接规划，8 条路线全部到达目标，44 次动作通过安全适配器的审计。** 这里复用了同一批任务和记录，执行者是确定性规划器。原实验中的语言模型看不到中途状态。本章的离线纠偏能读取模拟器的真实位置和动作历史，没有重新运行模型，也不能据此判断模型在新地图上的成功率。

## 什么时候还来得及转向

在原轨迹的每个动作之后，从当时的位置求一条经验证可走的最短路线。起点为 `(5,5)`，目标为 `(1,1)`，向北时第二个坐标减一。动作预算共 16 步，撞墙也消耗一步。

| 已执行动作 | 当前位置 | 剩余步数 | 已知路线最少步数 | 规划结果 |
|---:|---|---:|---:|---|
| 0 | (5,5) | 16 | 8 | 先向西 4 步，再向北 4 步 |
| 4 | (1,5) | 12 | 4 | 连续向北 4 步 |
| 12 | (1,5) | 4 | 4 | 最后一次可以接手的时机 |
| 13 | (1,5) | 3 | 4 | 预算不足，不派发新动作 |
| 16 | (1,5) | 0 | 4 | 回合已经结束 |

```sh
julia --project=. scripts/replay_gridworld_memory_routes.jl --html > routes.html
julia --project=. scripts/replay_gridworld_memory_routes.jl --task grid/08 --after 12 --html > recovery.html
julia --project=. scripts/replay_gridworld_memory_routes.jl --task grid/08 --after 13 --json
```

`--after` 统计已进入环境的动作，包括被墙或边界挡住的动作。没有进入环境的工具调用不计入。JSON 中的 `checkpoints` 列出每个时刻的状态，`first_infeasible` 是首次无法按已知路线抵达目标时已经执行的动作数。HTML 地图中的墙只用于事后查看。

## 从历史中找路

调用 `plan_gridworld_memory_route(environment, context; store)` 时，规划器会先核对检索上下文和记忆库快照，然后在独立环境里逐条回放命中的成功记录。任务名、地图、起终点、动作预算或轨迹摘要不匹配时，整次规划报错。当前回合也要从头重放，当前位置、终态以及每步转移必须吻合。

每次真正通过的移动为图增加一条双向边。静态 GridWorld 的移动可以原路返回。受阻动作只消耗预算，不提供新边。广度优先搜索只能沿这些边行走，可以拼接多份记录，也能沿本回合的来路返回。即使完整地图存在更短路径，规划器也不会使用从未走过的捷径。同长路线按北、东、南、西排序。多次走过同一条边时，优先引用检索顺序最靠前的记录。

`steps` 中每一步都带有方向 `direction`、记录编号 `memory_id`、原始步骤 `source_step` 和是否逆向使用 `reversed`。来自当前回合的边以 `memory_id = nothing` 标记。只有 `:ready` 返回可执行步骤。`:succeeded` 表示已到达，`:exhausted` 表示失败且回合已结束，`:insufficient_budget` 表示步数不足。最后一种状态只针对当前掌握的路线。

下例在已有的 `environment`、`context` 和 `store` 上规划，在单线程模拟器中只执行第一步。已有安全适配器应跨动作复用，以保留急停和幂等记录。

```julia
using LifeAI

adapter = SafeEnvironmentAdapter(environment)
plan = plan_gridworld_memory_route(environment, context; store)
if plan.status === :ready
    @assert observe_agent_environment(adapter).state_sha256 == plan.state_sha256
    action = AgentEnvironmentAction("move", first(plan.steps).direction)
    outcome = execute_safe_action!(adapter, action; idempotency_key="step-$(environment.actions + 1)")
end
```

规划不会移动在线环境，也不会把模拟轨迹写回记忆库。要从新回合开始，可用 `plan_gridworld_memory_route(spec, context; store)`。离线命令将[冻结的记忆库](../../../benchmark_results/chapter42_qwen3_environment_memory/environment-memory.jsonl)复制到临时目录，核对原实验的检索编号、上下文和每步环境转移。命令检查分数格式，不会重新计算嵌入、验证模型提示词或复现采样。

该方法依赖同一静态地图中已验证过的成功路线。无可用路线时不能依靠它探索。真实设备和动态环境的动作可能不可逆，不适用这里的双向边假设。
