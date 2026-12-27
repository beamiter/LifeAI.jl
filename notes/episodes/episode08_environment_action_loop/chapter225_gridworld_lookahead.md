# Chapter 225 — 去北边，还是试试南边？

[Episode 08](README.md) · [规划器](../../../src/agent/gridworld_lookahead.jl) · [导航](../../../src/agent/gridworld_navigation.jl) · [离线回放](../../../scripts/compare_gridworld_lookahead.jl) · [布局对照](../../../benchmarks/gridworld_lookahead.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter225_gridworld_lookahead/test_gridworld_lookahead.jl)

[上一章](chapter224_gridworld_guidance.md)有两条路线因为试探南边多走了两步。如果先走看得更远的北路，会怎样？

## 只改变一格墙

从仓库根目录运行以下命令，打开生成的 HTML，切换“南路封闭”和“南路畅通”。两张地图只差 (2, 3) 这一格。旧任务的沿途观测和新任务的初始视野都看不到它，所以切换地图后，两种策略各自的第一步都应保持不变。

```sh
julia --project=. scripts/compare_gridworld_lookahead.jl --html > lookahead.html
julia --project=. scripts/compare_gridworld_lookahead.jl --json > lookahead.json
```

| 预算 | 南路封闭，按距离 / 前瞻 | 南路畅通，按距离 / 前瞻 |
|---|---|---|
| 6 步 | 都向南，走 1 步后预算不足 | 都用 6 步到达 |
| 8 步 | 向南走 1 步后预算不足 / 向北 8 步到达 | 6 步 / 8 步 |
| 10 步 | 10 步 / 8 步 | 6 步 / 8 步 |

前瞻规划器从当前位置开始，沿已知可通行的格子做广度优先搜索。静态 GridWorld 中，相邻两格只要都可通行就能互相到达。每条候选路线搜索到目标或首个未知格 `probe` 为止，记录最后一个已知格 `via` 和到达它的步数 `known_steps`。

- 对含未知格的路线，先加上进入该格的一步，再加上从该格到目标的曼哈顿距离，得到乐观步数 `projected_steps`。已知路线直接使用实际步数。所有候选中的最小值就是 `lower_bound`。
- 排除乐观步数超过剩余预算的候选。对其余候选，将首个未知格到终点的曼哈顿距离 `uncertainty` 再加一次作为评分，已知路线加零。分数越低越好，同分先选该距离更小的路线，再按北、东、南、西的广度优先顺序决定。
- 每次只执行第一个已确认合法的动作，接收新观测后重算。评分用于排序，不能当成动作数或成功概率。

南路经 (1, 3) 试探 (2, 3)，预计 6 步，评分为 6 + 4。北路经 (3, 3) 试探 (4, 3)，预计 8 步，评分为 8 + 2。预算为 8 时两者同分，前瞻策略选北路。预算为 6 时只有南路入选。

## 从日志复现一次决策

沿用原来的来源规格和回放校验。默认仍是 `strategy=:frontier`。选用 `:lookahead` 后，每帧记录最乐观的候选 `optimistic` 和实际选中的 `chosen`。也可单独调用 `plan_gridworld_lookahead(explorer)`。

```julia
using LifeAI
include(abspath("scripts/compare_gridworld_lookahead.jl"))

mktempdir() do dir
    d = GridWorldLookahead.examples(true, 8)
    path = joinpath(dir, "survey.jsonl")
    id = only(GridWorldLookahead.Transfer.learn(path, [d.source])).memory_id
    store = load_agent_memory_store(path)
    context = select_agent_memory_context(store, "cross", [id])
    source_specs = Dict(id => d.source)
    run = run_gridworld_guided_exploration(d.target, context; store, source_specs, strategy=:lookahead)
    f = first(run.frames)
    @assert f.lower_bound == 6 && f.chosen.projected_steps == 8
    @assert f.chosen.score == f.optimistic.score == 10
    @assert run.success && verify_safe_adapter_audit(run.audit).verified_outcomes == 8
end
```

## 换起终点后再比较

运行 `julia --project=. benchmarks/gridworld_lookahead.jl`。在 5×3 地图上固定四个端点，穷举其余 11 格的 2,048 种布局。表中三组各做一次穷举。旧任务有 64 步预算，只有成功探索才写入日志。有记录就给双方相同的观测，没有记录就共用从零探索的结果。双方结束后才用全图反向广度优先搜索核对距离。

| 旧任务 | 新任务 | 有记录的布局 | 6 步内到达，按距离 / 前瞻 | 8 步内到达，按距离 / 前瞻 |
|---|---|---:|---:|---:|
| (1, 1) → (3, 3) | (1, 2) → (5, 2) | 1,145 | 681 / 681 | 707 / 709 |
| (1, 3) → (5, 1) | (1, 1) → (5, 3) | 468 | 403 / 403 | 451 / 453 |
| (1, 1) → (5, 3) | (2, 1) → (4, 3) | 903 | 875 / 887 | 887 / 903 |
| 合计 | | 2,516 | 1,959 / 1,971 | 2,045 / 2,065 |

三组端点、三档预算共 18,432 个对照条件。6 步内可达的有 2,070 个，8 步内可达的有 2,094 个。前瞻策略分别多完成 12 个和 20 个，没有丢掉按距离策略已完成的任务。两档预算会重复计算同一布局。

64 步预算下两种策略都完成了全部 2,095 个可达任务。成功路线总步数从 10,844 降到 10,760，25 条更短，6 条更长。第一组中，上章的两条绕路都缩短了两步，另外两条路线各多走两步，合计步数不变。前瞻并不保证最短路线。上述数字只计新任务的移动，不含旧任务采集和重放成本。

## 模拟器的等待时间

[安全执行器](../../../src/agent/safety.jl)派发内存中的 GridWorld 动作后，先让出一次执行机会。若任务还没完成，扣除已经用掉的时间再等待。急停、超时和审计检查仍然生效。Julia 任务协作调度无法保证硬实时，其他环境继续使用原来的等待方式。

在 Zen 4、Julia 1.12.6 单线程上连续派发 32 个向东动作，预热后交替运行 11 轮，耗时中位数从 123.76 ms 降到 1.86 ms。计时只含模拟器初始化和带超时的动作派发，不含规划和审计。两边转换记录相同，另经完整执行器核验 32 条结果。实验只覆盖静态模拟环境，没有训练模型、使用 GPU 或控制实体设备。
