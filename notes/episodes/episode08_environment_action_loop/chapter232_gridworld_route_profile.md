# Chapter 232 — 最短路上的必经格

[Episode 08](README.md) · [路线分析](../../../src/agent/gridworld_route_profile.jl) · [交互回放](../../../scripts/gridworld_route_profile.jl) · [观测实验](../../../benchmarks/gridworld_route_observations.jl) · [单步基准](../../../benchmarks/gridworld_search.jl) · [测试](../../../test/episodes/episode08_environment_action_loop/chapter232_gridworld_route_profile/test_gridworld_route_profile.jl)

在一张 7 × 7 的地图上，从 (1,4) 走向 (7,4)。起点只能看见相邻的格子。如果未知格都能走，最短路只有一条，必须穿过正中间的 (4,4)。向东走两步后，刚好能看到这格是一堵墙。此时还要走六步，却有了六条同样短的路线。向北或向南都能绕开墙，没有任何一个中间格是这六条路线都要经过的。

```julia
using LifeAI

spec = GridWorldSpec(; id="crossing", width=7, height=7, start=(1,4),
                     goal=(7,4), walls=[(4,4)], max_actions=10)
env = GridWorldEnvironment(spec)
e = GridWorldExplorer(observe_agent_environment(env);
                      spec_sha256=spec.sha256, known_size=(7,7))
initial = gridworld_route_profile(e)
@assert initial.routes == 1 && initial.lower_bound == 6
@assert initial.mandatory[3] == (step=3, position=(4,4), known=false)
for _ in 1:2
    f = plan_gridworld_detour(e)
    update_gridworld_explorer!(e, step_agent_environment!(env, f.action))
end
fork = gridworld_route_profile(e)
@assert fork.position == (3,4) && fork.lower_bound == 6
@assert fork.layers[2] == [(3,3),(3,5)]
@assert fork.routes == 6 && isempty(fork.mandatory)
```

## 从每一步的候选格看所有最短路

`gridworld_route_profile(e)` 只读取探索器。它使用目标、历次观测和可选的公开尺寸。它列出完整乐观地图上的最短路，不应用[上一章](chapter231_gridworld_interior.md)的范围偏好，也不执行动作。

- `layers[1]` 是当前位置，`layers[d+1]` 是恰好走 d 步后可能到达的位置，每层按横、纵坐标排序。最后一层只有目标。
- `mandatory` 按先后列出所有最短路共有的中间格，排除当前位置和目标。`known=true` 表示已有证据确认此格可通行。更长的路线可能绕开该格。
- `routes` 是最短路线总数。到达 `typemax(Int)` 后停止累加。多条路线可以共享同一处未知障碍，路线数不能直接换算成成功概率。

从目标反向计算各格的距离，再从当前位置出发，每步只保留距离减少一的邻格，按层去重。这样的前缀一定能够补成一条最短路。反过来，任何最短路的每一步都必须让剩余距离减少一。因此中间层只有一个格子，当且仅当所有最短路都经过它。整个判断不依赖路线条数，计数饱和仍然有效。[探路策略](chapter229_gridworld_scout.md)也使用这一判断，直接逐层选取未确认的必经格。

| 状态 | 含义 | 路线与距离 |
|---|---|---|
| `:ready` | 乐观最短路在预算内 | 返回所有层 |
| `:insufficient_budget` | 乐观最短路已超预算 | 仍返回所有层 |
| `:unreachable` | 连乐观地图也没有通路 | 0 条，距离未知 |
| `:succeeded` | 当前位置就是目标 | 1 条零步路线 |
| `:exhausted` | 步数已用完且未成功 | 跳过搜索，条数与距离均为 `nothing` |
| `:search_limit` | 搜索矩形超过 65,536 格 | 同样跳过搜索，原规划器仍能退回前沿策略 |

## 发现一堵墙时，距离会怎样变

在 8 × 8 地图上公开尺寸，隐藏墙，起点为 (1,1)，终点为 (8,8)。固定种子 2320818，按三种独立放墙概率各生成 1,000 张图，起终点保持开放。每张只尝试一次，最多走 18 步，每步采用 `plan_gridworld_detour`。

假如行动前的乐观距离为 L，沿推荐方向走一步后，剩余距离应为 L − 1。如果新观测表明先前的某个必经格是墙，所有旧的最短路线都会失效。新距离必须大于 L − 1，或者已经确定断路。这里按动作计数，一次观测发现多堵墙也只记一次。

| 放墙概率 | 成功地图 | 动作 | 出发前有未知必经格 | 发现必经格是墙 | 距离高于 L − 1 且仍有路 | 断路 |
|---|---:|---:|---:|---:|---:|---:|
| 10% | 957 | 13,954 | 359 | 38 | 150 | 15 |
| 25% | 601 | 11,992 | 1,289 | 232 | 734 | 118 |
| 40% | 159 | 7,392 | 1,400 | 408 | 998 | 320 |

33,338 个动作中，有 678 次发现了阻塞必经格的墙，每一次都验证了上面的判断。反过来，距离升高或断路共有 2,335 次。即使没有挡住全局必经格，新墙也可能同时挡住所选出口的所有最短路线。Python 另用正向搜索求各步最短前缀的交集，三个批次的汇总逐项一致。

## 搜索开销

[搜索表](../../../src/agent/gridworld_search.jl)把坐标平移到局部矩形，按格保存通行信息与距离标签。绕行搜索只保留相邻两层的待处理格子。反向搜索首次发现起点时，仍要处理完当前这一层，才能把来自不同方向的同长路线算全。大矩形中起终点相近，或终点四周已经封闭时，仍使用稀疏字典。搜索面积上限和权衡策略的扩展次数上限保持不变。

下表比较 `bcf0550` 和本版。使用 Julia 1.12.6、单线程、Zen 4，从公开尺寸的空方格左上角向右下角规划第一步。两版预热后交替测量 15 轮，每轮先将线程 CPU 时间和分配字节数除以调用次数，再分别取 15 轮的中位数。不含环境执行、首次编译和额外的路线分析。

| 地图 | 策略 | 旧版 → 新版，微秒 | 旧版 → 新版，字节 |
|---|---|---:|---:|
| 8 × 8 | 绕行 | 16.59 → 2.97 | 16,352 → 3,184 |
| 8 × 8 | 权衡 | 23.39 → 9.53 | 15,872 → 3,456 |
| 32 × 32 | 绕行 | 560.34 → 57.87 | 266,464 → 29,848 |
| 32 × 32 | 权衡 | 381.96 → 52.93 | 227,720 → 30,120 |
| 128 × 128 | 绕行 | 6,599.76 → 358.62 | 4,449,200 → 435,728 |
| 128 × 128 | 权衡 | 5,323.54 → 659.63 | 3,593,224 → 436,000 |

共享主机计时会波动，收益还取决于实际扩展的格子数量。已有远处观测但目标很近时，绕行从 5.67 变为 5.70 微秒。256 × 256 地图上若目标相邻的两格都已被封住，绕行仅访问目标，分配从 1,296 变为 1,328 字节。4,000 组随机观测对照中，两种规划器的返回值和探路目标都与旧版一致。

## 复现

```sh
julia --project=. scripts/gridworld_route_profile.jl --html > routes.html
julia --project=. scripts/gridworld_route_profile.jl --json > routes.json
julia --project=. benchmarks/gridworld_route_observations.jl
julia --project=. benchmarks/gridworld_search.jl
```

打开本地 HTML，在“直路上的墙”里向前走两步。点击柱状图的第 1 步，可以同时看到两处候选位置。切换到“只剩四步”，同一处墙让六条最短路全部超出预算。最后一条命令测量本地当前版本的单次调用，采用墙钟时间，适合在同一台机器上比较。
