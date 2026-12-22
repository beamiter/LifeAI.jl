# Chapter 162 — 视频抽帧与运动目标计数

[Episode 10](README.md) · 2026-12-22 Closed · [逐条回答和抽帧索引](../../../benchmark_results/qwen3_vl_frame_pairs/summary.json)

## 问题与改动

在 [Chapter 160](chapter160_qwen3_vl_batch_sampling.md) 的合成视频里，同一个黄色方块在 16 和 32 帧输入下被误数为两个。Qwen3-VL 的视觉输入按两帧组成时间块。对于 256 帧的原视频，均匀抽 16 帧会把源帧 0 和 17、34 和 51 等送进同一个块。物体在这段时间内已经明显移动。为检验帧间距的影响，增加 `frame_sampling=:adjacent_pairs`，把相邻的两个源帧作为一组，再将这些组均匀铺开。

- 默认 `:uniform` 沿用原有的逐帧均匀采样。新策略要求时间因子为 2，采样总数仍由帧率和上下限决定。
- 至少两对时，起点覆盖 0 到 `total_frames - 2`，使用整数运算四舍五入。只允许一对时选中间两帧。每个时间块的时间戳仍取两枚实际源帧时间的中点。
- 直接接受本地容器的解码、处理和聊天接口支持该参数，JSON 消息可传字符串 `"adjacent_pairs"`。对已采样数组或已解码视频重复请求配对会被拒绝。容器标注帧数与实际值不符时，重读仍使用调用方选择的策略。所有源帧仍计入解码字节限制。

```julia
messages = [(role="user", content=Any[
    (type="video", video="clip.mp4", target_fps=4.0, max_frames=16,
     frame_sampling=:adjacent_pairs),
    (type="text", text="视频中同时出现了几个黄色方块？只回答一个阿拉伯数字。"),
])]
answer = generate_hf_qwen3_vl(vision, decoder, tokenizer, messages; cache=:static)
```

## 同一帧预算的比较

[GPU 实验](../../../scripts/verify_qwen3_vl_frame_pairs.jl)使用同一个 BF16 模型和贪心解码。在 8 个 96×128、8 fps、每段 256 帧的合成 MP4 上分别抽取 16 和 32 帧。逐帧检查全部 2,048 帧的亮色区域与合成位置一致。单目标包含原始双轴运动、静止、慢速和快速。双目标包含静止、慢速、快速和相向运动，两个方块走不同的水平通道，始终可见。

计数问题固定为上面的中文提示。去掉首尾空白后，完整回答必须等于正确数字。各策略共 16 次计数，来自相同 8 个视频的两档采样，不能当成 16 段独立视频。

| 每段采样帧数 | 视觉 token | 均匀抽帧 | 相邻帧配对 |
| ---: | ---: | ---: | ---: |
| 16 | 96 | 4/8 | 8/8 |
| 32 | 192 | 4/8 | 8/8 |

均匀抽帧时，原始和快速单方块都被数成两个。快速双方块被数成四个，相向运动被数成四个或三个。两种策略对静止和慢速样例都答对了。

另用第 160 章的开放式描述问题复测原视频。16 帧和 32 帧时，配对后的描述从两个方块改为一个。四档配对请求的动态和复用静态缓存输出及 logits 哈希相同。模型仍未在描述中给出完整折返过程。配对减少了组内运动，代价是组间时间间隔变长，可能错过短暂动作。没有更改默认策略。单目标折返的单独评估见 [Chapter 163](chapter163_qwen3_vl_motion.md)。

## 复现

使用 [Chapter 157](chapter157_qwen3_vl_long_video.md) 的 Julia 环境和 [Chapter 161](chapter161_qwen3_vl_bf16_long.md) 的归档路径 `W`。

```bash
JULIA_CUDA_HARD_MEMORY_LIMIT=24GiB "${JL[@]}" scripts/verify_qwen3_vl_frame_pairs.jl \
  "$M" "$W/square.mp4" "$OUT/pairs"
"${JL[@]}" examples/qwen3_vl_batch.jl "$M" "$W/square.mp4" 48 adjacent_pairs
```
