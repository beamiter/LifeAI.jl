# Chapter 224 — 旧任务看过的岔路，还要再走一次吗

[Episode 08](README.md) · [导航](../../../src/agent/gridworld_navigation.jl) · [局部探索](../../../src/agent/gridworld_exploration.jl) · [离线回放](../../../scripts/guide_gridworld_exploration.jl) · [布局对照](../../../benchmarks/gridworld_guided_exploration.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter224_gridworld_guidance/test_gridworld_guidance.jl)

[第 223 章](chapter223_gridworld_transfer.md)只沿确实走过的边拼接路线。如果旧轨迹没有通向新终点，原来的执行器会从头探索。这里尝试利用另一种信息。虽然智能体在某个岔路口只走了一个方向，它当时也看到了其他方向能否通行。

**在示例地图中，旧任务从左上角走到下方中点，从未到过右侧的新终点。** 旧任务试过北侧通道，在 (2, 1) 发现前方是墙。新任务从左侧中点出发。只靠本次观测要走 10 步，带着旧观测可以直接向南，6 步到达。

## 看两边何时知道前方是墙

在仓库根目录运行以下命令，离线打开生成的 HTML。两边同步显示各自已知的格子。问号会随着观测逐步消失，回放文件中没有完整的墙体清单。

```sh
julia --project=. scripts/guide_gridworld_exploration.jl
julia --project=. scripts/guide_gridworld_exploration.jl --html > guidance.html
julia --project=. scripts/guide_gridworld_exploration.jl --json > guidance.json
```

| 条件 | 从零探索 | 带着旧观测探索 |
|---|---|---|
| 旧任务留下 5 格观测，新预算 10 步 | 10 步到达 | 6 步到达 |
| 旧任务提前在 (2, 1) 结束，新预算 10 步 | 10 步到达 | 10 步到达 |
| 完整旧观测，新预算 6 步 | 走 2 步后预算不足 | 6 步到达 |
| 完整旧观测，新预算 5 步 | 原地停止 | 原地停止 |
| 另一张地图，预算 64 步 | 8 步到达 | 10 步到达 |

第二行的旧任务也到过 (2, 1)，但它在此处终止。模拟器在终止观测中省略所有出口，不能据此把周围标成墙。规划器必须再走到这个格子才知道它是死路。测试还在两张只有隐藏墙体不同的地图上检查了它们何时开始选择不同的动作。

## 怎么使用和核对

```julia
using LifeAI
include(abspath("scripts/guide_gridworld_exploration.jl"))

mktempdir() do dir
    d = GridWorldGuidance.examples()
    path = joinpath(dir, "survey.jsonl")
    source = only(GridWorldGuidance.Transfer.learn(path, [d.survey]))
    store = load_agent_memory_store(path)
    context = select_agent_memory_context(store, "从西到东", [source.memory_id])
    source_specs = Dict(source.memory_id => d.survey)
    target = d.target(6)
    route = plan_gridworld_transfer(target, context; store, source_specs)
    @assert route.status === :no_known_route
    run = run_gridworld_guided_exploration(target, context; store, source_specs)
    @assert run.success && verify_safe_adapter_audit(run.audit).verified_outcomes == 6
    decision = first(run.frames)
    @assert decision.action.value == "south" && decision.visited_cells == 1
    @assert run.views[decision.view_index].source_step == 5
end
```

- 显式调用 `run_gridworld_guided_exploration` 才会使用旧观测。它核对所选日志快照和每个来源的原始规格，逐条回放，检查来源与目标的地图尺寸和墙体一致。记录失效、地图变化或重放不符都会在派发前报错。执行器只操作新建的模拟器，不写入日志。
- 每个非终止位置保留按上下文顺序最先出现的一份出口观测。`source_step` 从初始观测的 0 开始。旧观测不会增加本次的 `visited_cells`。即使新终点曾经被完整观测，也必须实际进入它才算完成。
- 规划器只从知道出口的格子向外扩展。在候选格子中优先选择已知路程加剩余曼哈顿距离最小的一个，逐步重新决策。`frontier_from` 是看到该候选格子的地点。`view_index` 指向对应的旧观测，若本次已亲自到访或没有候选则为 `nothing`。
- 这是一种探索策略，可以尝试以前看过但未走过的出口，也可能绕路。需要严格复用走过的边时，仍可调用 `run_gridworld_navigation` 并设置 `explore_on_miss=false`。

## 固定四个端点，改变其余 11 个格子

运行 `julia --project=. benchmarks/gridworld_guided_exploration.jl`。在 5×3 地图上固定旧任务的 (1, 1) 和 (3, 3)，新任务的 (1, 2) 和 (5, 2)，穷举其余 11 格的全部 2,048 种布局。旧任务有 64 步预算，仅保存成功的探索。没有可用记录时两种策略都采用从零探索。所有执行结束后才用独立的反向广度优先搜索核对距离和预算。

| 新任务预算 | 全图可达 | 预算内可达 | 从零到达 | 带旧观测到达 |
|---|---:|---:|---:|---:|
| 6 步 | 724 | 712 | 544 | 681 |
| 64 步 | 724 | 724 | 724 | 724 |

903 种布局没有可用的旧任务记录。其余布局中，只有 9 种能完全沿已走过的边完成新任务。另有 1,136 种有记录却没有完整通路。**6 步预算下多完成的 137 个任务全部来自这 1,136 种布局。** 仍有 31 个在预算内可达的任务没能完成。

64 步预算下，两种策略都到达了所有可达目标。只统计这 724 个任务的实际移动，从零探索共走 4,376 步，带着旧观测共走 3,958 步，减少 418 步。152 条路线变短，570 条持平，2 条变长。

## 为什么有时会多走两步

回放中的“反例”采用另一张地图。旧任务从北侧通往下方中点，沿路观测足以算出向北至少需要 8 步。向南试探的乐观估计只有 6 步，所以带旧观测的智能体先向南走，发现死路后折返，最终用了 10 步。从零探索时两边的估计相同，按固定顺序优先向北，恰好 8 步到达。

上述结果只适用于这组静态模拟任务。比较仅计算新任务的移动，不包含旧任务采集或重放验证的成本。实验未调用语言模型，也未训练参数或控制真实设备。
