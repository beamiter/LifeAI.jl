# Chapter 223 — 跨任务复用走过的路线

[Episode 08](README.md) · [规划](../../../src/agent/gridworld_memory_route.jl) · [执行](../../../src/agent/gridworld_navigation.jl) · [演示](../../../scripts/transfer_gridworld_routes.jl) · [穷举实验](../../../benchmarks/gridworld_transfer.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter223_gridworld_transfer/test_gridworld_transfer.jl)

[第 222 章](chapter222_gridworld_revisits.md)保存了一次成功探索，供下次执行同一任务时复用。如果起点和终点都变了，两次旧探索还能帮上忙吗？

两次探索都从下方的接合点出发。第一次向西走到左侧，第二次向东走到右侧。新任务要从左走到右。只保留其中任意一条记录，都找不到完整路线。**合并两条记录后，沿西段反向走 3 步，再沿东段正向走 3 步，刚好到达。** 相同的 6 步预算下，从零探索先向北试探，走了 2 步就发现剩余步数不够。

## 离线回放

在仓库根目录运行以下命令。脚本在临时目录保存两条原始记录，重新加载后分别测试六种条件。HTML 内嵌数据，打开后可以拖动滑块，按步查看来源和移动方向。

```sh
julia --project=. scripts/transfer_gridworld_routes.jl
julia --project=. scripts/transfer_gridworld_routes.jl --html > transfer.html
julia --project=. scripts/transfer_gridworld_routes.jl --json > transfer.json
```

| 条件 | 记忆规划结果 | 实际执行 |
|---|---|---|
| 仅西段或仅东段 | 缺少通路 | 关闭探索，原地等待 |
| 合并两段 | 已知最短 6 步 | 6 步到达，逐步引用原始记录 |
| 预算降为 5 步 | 已知路线超出预算 | 保留全部预算 |
| 终点移至右上角，预算 12 步 | 缺少最后一段 | 关闭探索，原地等待 |
| 同一新终点，允许探索 | 缺少最后一段 | 从起点按局部观测探索，11 步到达 |

## 使用自己的任务规格

`plan_gridworld_transfer` 只规划。它接受目标规格或已有的模拟器，先按原始规格逐条重放选中的记录，再核对当前回合。它只使用重放中实际通过的边。静态 GridWorld 的移动可逆，因而同一条边也能反向使用。`memory_id`、`source_step` 和 `reversed` 分别给出每一步的出处、原始步号和方向。若这一步来自当前回合，`memory_id` 为 `nothing`。

`run_gridworld_navigation` 在新建的模拟器里执行，并返回动作、路径和可复核的安全审计。示例借用演示脚本采集两次探索，调用方提供原始任务规格。读记忆和执行新任务都不会追加日志。

```julia
using LifeAI
include(abspath("scripts/transfer_gridworld_routes.jl"))

mktempdir() do dir
    data = GridWorldTransfer.examples()
    path = joinpath(dir, "routes.jsonl")
    learned = GridWorldTransfer.learn(path, data.sources)
    store = load_agent_memory_store(path)
    ids = [row.memory_id for row in learned]
    source_specs = Dict(row.memory_id => row.spec for row in learned)
    context = select_agent_memory_context(store, "从西侧到东侧", ids)
    run = run_gridworld_navigation(data.target, context; store, source_specs)
    @assert run.mode === :transfer && run.success
    @assert verify_safe_adapter_audit(run.audit).verified_outcomes == 6
    @assert [s.source_step for s in run.plan.steps] == [3, 2, 1, 1, 2, 3]
    fallback = run_gridworld_navigation(data.unseen, context; store, source_specs)
    @assert fallback.plan.status === :no_known_route
    @assert fallback.mode === :explore && fallback.success
end
```

- 所有来源与目标的宽、高、墙体必须一致。任务名、起终点、预算可变。记录与所传日志快照不匹配、原始规格缺失或回放不符都会在派发前报错，未被最终路线采用的记录也要验证。旧接口 `plan_gridworld_memory_route` 仍要求同一任务。
- `:no_known_route` 只说明已有证据无法连通。此时默认从头探索，指定 `explore_on_miss=false` 可以停下。完全没有记录时直接调用 `run_gridworld_navigation(spec)`。局部探索器只能看到本次观测和本次走过的路。
- `:insufficient_budget` 表示已知最短路线超过预算，执行器不会再试走。真实地图上仍可能存在未知捷径。只有规划状态为 `:ready` 时，记忆规划才会给出动作。

## 512 种布局的对照

运行 `julia --project=. benchmarks/gridworld_transfer.jl`。在 4×3 地图上固定左端 (1, 2)、接合点 (2, 3) 和右端 (4, 2) 为空地，遍历另外 9 格的全部墙体组合。两次历史探索各有 64 步预算，只保留成功探索。新任务的预算固定为 5 步。三种策略各自执行完毕后，才用全图距离判断能否到达。

| 新任务策略 | 到达数 | 说明 |
|---|---:|---|
| 从零探索 | 208 | 其中 7 个任务仅靠旧记录无法完成 |
| 仅复用记忆 | 232 | 其中 31 个任务从零探索未完成，224 个任务单独使用任一来源均未完成 |
| 先复用，缺路时探索 | 239 | 1,348 次动作通过审计，覆盖本组全部可达任务 |

另外 273 种布局不可达。仅复用记忆时，80 种布局没有可用来源，200 种有来源却没有完整通路。232 次成功都达到了全图最短步数。这个结果限于这组固定端点、预算与静态地图。新任务的步数不包含两次历史探索的成本。实验没有训练模型，也没有控制真实设备。
