# Chapter 222 — 第一次走过的弯路，第二次能避开吗

[Episode 08](README.md) · [写入策略](../../../src/agent/gridworld_exploration_memory.jl) · [复访脚本](../../../scripts/revisit_gridworld.jl) · [穷举实验](../../../benchmarks/gridworld_revisits.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter222_gridworld_revisits/test_gridworld_revisits.jl)

[第 221 章](chapter221_gridworld_exploration.md)的探索器只靠局部观测前进。遇到死路时，它要亲自走回岔路口。本章把成功探索的原始轨迹写入日志。下次到访时，先验证这条记录，再让[第 220 章](chapter220_gridworld_memory_routes.md)的规划器沿实际走过的边寻找最短路线。

**10 道示例第一次合计走了 66 步，重新加载记忆后合计走了 56 步。** 这是确定性模拟器中的路线复用。两次运行都没有调用语言模型，模型参数也没有更新。

## 两个进程，使用同一份日志

```sh
julia --project=. scripts/revisit_gridworld.jl --learn routes.jsonl
julia --project=. scripts/revisit_gridworld.jl --recall routes.jsonl --html > revisit.html
julia --project=. scripts/revisit_gridworld.jl --recall routes.jsonl --json > revisit.json
```

建议给示例单独指定一份日志。第一条命令会逐题追加记录，按固定的任务运行 ID 重试时，已存在且完全相同的事件会被跳过。同一 ID 若对应不同记录则报错，前面已写入的任务会保留。后两条命令只读取既有日志。省略 `--learn` 和 `--recall` 时，脚本使用临时目录，运行后删除临时日志。HTML 可在本地离线打开，拖动滑块即可对比每一步的位置和动作出处。

| 任务 | 首次探索 | 重新加载后 | 原因 |
|---|---:|---:|---|
| 岔路 `fork/12` | 10 | 6 | 前 4 步探路并回到起点，复访从原第 5 步开始 |
| 长廊 `corridor` | 12 | 6 | 前 6 步走到死路后返回，复访直接走下方通道 |
| 第 40 章 8 个任务 | 44 | 44 | 已经走出最短路线 |

原始轨迹保留在 `first_actions` 和 `first_path` 中。`revisit_steps` 里的 `memory_id` 和 `source_step` 标明每步引用的记录和原始步骤，`reversed` 表示是否反向使用。地图中的墙只在报告中展示。示例按已知运行 ID 选记录，检索过程不需要嵌入模型。

## 哪些轨迹能进入记忆

- 每次探索使用一个新建的安全适配器。只有成功抵达目标、每次动作均获接受的完整回合才有资格写入。急停、重置、重放请求、被拒绝或执行失败的请求均使本回合失去资格。
- 提交前核对审计摘要、请求与实际转移，并在独立模拟器内按相同规格重走。随后从初始观测重建探索器，逐步确认它在当时会选同一个方向。直接手写一条成功捷径也会被拒绝。
- 显式调用 `agent_environment_memory_events` 可检查待写记录，持久化需要调用 `append_agent_environment_events!`。模型工具轨迹仍使用第 42 章的原策略，两种来源不能互换。
- 日志保存原始方向、规格摘要、策略版本和转移证据。安全审计在写入时检查，审计原件由调用方保管。重载后可以重算模拟器状态和探索决策，无法仅凭这份日志证明设备真实执行过这些动作。
- 回访必须使用相同的静态地图、起终点、任务名和动作预算。墙体改变、轨迹或摘要不匹配时停止复用。

## 最小示例

```julia
using LifeAI

spec = GridWorldSpec(; id="fork", width=5, height=3, start=(1, 2), goal=(5, 2),
                     walls=[(2, 2), (3, 2), (4, 2), (3, 1)], max_actions=12)
mktempdir() do dir
    path = joinpath(dir, "routes.jsonl")
    store = load_agent_memory_store(path; create=true)
    adapter = SafeEnvironmentAdapter(GridWorldEnvironment(spec))
    initial = observe_agent_environment(adapter)
    explorer = GridWorldExplorer(initial; spec_sha256=spec.sha256)
    while true
        plan = plan_gridworld_exploration(explorer)
        plan.status === :ready || break
        obs = observe_agent_environment(adapter)
        @assert obs.state_sha256 == plan.state_sha256
        move = step_agent_environment!(adapter, plan.action; idempotency_key="move-$(obs.step + 1)")
        update_gridworld_explorer!(explorer, move)
    end
    receipt = append_agent_environment_events!(store, adapter, spec;
        policy=gridworld_exploration_memory_policy(), run_id="visit/1")
    @assert receipt.admitted
    fresh = load_agent_memory_store(path)
    ctx = select_gridworld_memory_context(fresh, spec, gridworld_memory_query(initial), receipt.event_ids)
    plan = plan_gridworld_memory_route(spec, ctx; store=fresh)
    @assert [s.source_step for s in plan.steps] == collect(5:10)
end
```

## 穷举固定起终点的 4×3 地图

运行 `julia --project=. benchmarks/gridworld_revisits.jl`。起点为 (1, 2)，目标为 (4, 2)，动作预算为 64 步。对其余 10 个格子枚举所有墙体组合。每个回合用独立临时日志，首次探索结束后才计算全图最短距离。成功回合都要从磁盘重新加载，在新的安全适配器中实际走完复访路线。

| 指标 | 结果 |
|---|---:|
| 可达且写入成功 | 407 / 407 |
| 不可达且未写入 | 617 / 617 |
| 复访路线缩短 | 31 / 407 |
| 首次探索总步数（成功回合） | 1,609 |
| 复访总步数 | 1,523 |
| 复访达到全图最短步数 | 407 / 407 |

两次相差 86 步。这里的 407 条复访路线都与全图最短距离相同，算法只保证在已经走过的边组成的图中找到最短路线。较大地图可能存在从未走过的捷径。省下的移动步数也不等于节省的运行时间，验证和检索本身仍有开销。
