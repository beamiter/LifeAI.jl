# Chapter 170 — 实拍视频的单目标流式尺度跟踪

[Episode 10](README.md) · CPU 验证通过 · [跟踪器](../../../scripts/qwen3_vl_real_tracking.jl) · [归档重放](../../../scripts/replay_qwen3_vl_real_tracking.jl) · [回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter170_qwen3_vl_real_tracking/test_qwen3_vl_real_tracking.jl)

[第 167 章](chapter167_qwen3_vl_real_video.md)保存了两段实拍视频的逐帧检测框。[Python 离线实验](../../qwen3_vl_real_video_replay.md)比较了首帧校准和尺度平滑。本章用独立的 Julia 实现逐次接收检测框，保留当前尺度和首帧校准参数，无需保存历史帧。跟踪器只使用 Julia Base，可直接在已有推理脚本中调用。

## 从一个标注框开始

每个视频需要原图宽高和首帧人工标注。检测框沿用 `parse_qwen3_vl_grounding_box` 的整数格式，顺序为左、上、右、下，取值范围为 0 到 1000。首帧标注使用原图像素的左上角横纵坐标、宽和高。返回框使用原图像素的左、上、右、下，允许小数。

```julia
include("scripts/qwen3_vl_real_tracking.jl")
tracker = Qwen3VLScaleTracker(0, (400,400,600,600), (128,96,64,48);
    width=320, height=240)

@assert track_qwen3_vl_box!(tracker, 5, (300,300,700,700)) == (112,84,208,156)
@assert track_qwen3_vl_box!(tracker, 9, nothing) === nothing
@assert track_qwen3_vl_box!(tracker, 13, (400,400,600,600)) == (120,90,200,150)

reset_qwen3_vl_tracker!(tracker, 0, (0,0,1000,1000), (0,0,640,200);
    width=640, height=200)
@assert track_qwen3_vl_box!(tracker, 1, (0,0,500,500)) == (0,0,400,125)
```

- 同一视频的源帧号必须严格递增。允许跳帧。每个有效观测更新一次，平滑系数不随帧间隔变化。
- 首帧检测决定宽高缩放比例与相对中心偏移。后续先校准并裁剪，再取 1、宽度比、高度比三者的中位数，两项比值都以首帧标注为分母。新尺度取该中位数与上次尺度的平均值，初值为 1。围绕校准框的当前中心缩放首帧标注尺寸，最后再裁剪到图像边界。
- 漏检时传入 `nothing`。漏检和校准后完全出界都会消耗帧号，返回 `nothing` 并保留上次尺度。首帧若漏检，当前视频始终无法校准。格式或范围无效的输入抛出 `ArgumentError`，允许更正后重试同一帧。
- 每个活动视频使用独立状态。切换视频时调用 `reset_qwen3_vl_tracker!`，可同时改变图像尺寸。使用 `controls=true` 可取回包含平滑结果 `smoothed` 和五个对照框的命名元组。

### 跟踪器本身的分配量

在上面的 Julia 会话中继续执行以下代码。Julia 1.12.6 默认优化级别下，预热后连续 10,000 次更新的累计堆分配为 0 字节。输入为整数元组，循环只累加返回框的左边界，不包含视频解码、检测、记录输出或离线评分。

```julia
function stream_sample!(state, n)
    total = 0.0
    for i in 1:n
        box = iseven(i) ? (400,400,600,600) : (300,300,700,700)
        total += track_qwen3_vl_box!(state, i, box)[1]
    end
    return total
end

function measure_stream()
    args = (0, (400,400,600,600), (128,96,64,48))
    state = Qwen3VLScaleTracker(args...; width=320, height=240)
    stream_sample!(state, 5)
    reset_qwen3_vl_tracker!(state, args...)
    return @allocated stream_sample!(state, 10_000)
end
@show measure_stream()
```

## 归档核对

```bash
julia --startup-file=no --project=. test/episodes/episode10_qwen3_vl_efficient_generation/chapter170_qwen3_vl_real_tracking/test_qwen3_vl_real_tracking.jl
julia --startup-file=no --project=. scripts/replay_qwen3_vl_real_tracking.jl
julia --startup-file=no --project=. scripts/replay_qwen3_vl_real_tracking.jl --frames > tracking.json
julia --startup-file=no --project=. scripts/replay_qwen3_vl_real_tracking.jl --check-python
```

重放脚本用 SHA-256 校验[第 167 章归档](../../../benchmark_results/qwen3_vl_real_video/summary.json)，使用 JSON3 读取原始检测框及标注。每组 32 帧，首帧只作初始化。其余帧的标注在预测后用于评分。即使漏检，评分器也会要求标注包含四个有限的非布尔实数，框的宽高必须为正且完全落在图像内。只有最后一条命令需要 Python 3.10 或更新版本，它调用[已有 Python 参考实现](../../../scripts/replay_qwen3_vl_real_video.py)，逐项核对六种方法的坐标、IoU、中心误差、汇总指标和源帧号。

Julia 1.12.6 独立测试通过 156 项。两段视频、两种输入尺寸、两种视觉精度共 8 组，排除首帧后 248 帧的 1,488 个方法结果均与 Python 一致，帧号和计数等离散字段逐项精确匹配，坐标与连续指标的绝对容差为 `1e-10`。下表列出放大两倍时的平均 IoU。

| 视频 | 视觉塔 | 固定首帧标注 | 逐帧校准 | 尺度平滑 |
| --- | --- | ---: | ---: | ---: |
| David | BF16 | 0.275 | 0.681 | 0.700 |
| David | Float32 | 0.275 | 0.699 | 0.692 |
| FaceOcc2 | BF16 | 0.578 | 0.476 | 0.567 |
| FaceOcc2 | Float32 | 0.578 | 0.477 | 0.565 |

同一组归档的重复计算只验证了实现一致性。David 的 Float32 结果在平滑后下降，FaceOcc2 的平滑结果仍低于固定首帧标注。本章未新增视频或运行模型，未改变默认生成行为，也未验证多目标身份关联。
