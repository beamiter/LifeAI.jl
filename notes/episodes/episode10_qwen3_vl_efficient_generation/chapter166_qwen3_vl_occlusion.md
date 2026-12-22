# Chapter 166 — 双目标短时遮挡与身份恢复

[Episode 10](README.md) · 2026-12-22 Closed · [逐帧检测和身份评分](../../../benchmark_results/qwen3_vl_occlusion/summary.json)

## 目标与实现

第 165 章要求两枚目标始终可见。本章让两个同色方块短暂消失，验证它们再次出现时能否维持原身份。缺失位置必须留空。缺失时间过长、预测偏差过大或关联路径存在歧义时，拒绝输出完整轨迹。

[跟踪入口](../../../scripts/track_qwen3_vl_occlusion_cuda.jl)把视频采样帧作为独立图像送入 BF16 模型，每批 4 张，统一提示要求只定位当前可见的黄色方块。合规空列表代表未检测到目标。非法回答仅用水平翻转复核一次，复核失败时拒绝轨迹。模型看不到遮挡时刻、真实框或历史身份。

[关联算法](../../../scripts/qwen3_vl_occlusion.jl)要求第一帧有两个中心不同的框，按中心 y、x 顺序建立身份。每个身份只保留最近两次有效检测，按实际源帧号间隔外推中心。只有一个历史观测时沿用上一中心。对一个或两个当前检测枚举可行分配，选择预测残差总和最小的一组。默认单框残差上限为归一化坐标 250，两种可行分配的总代价差至少为 20。预测中心只用于选择匹配，永远不回填为检测框。

纯关联函数默认最多允许连续缺失 3 个采样点。本章视频命令和实验显式允许 4 个。输出 `tracks` 中缺失记为 `nothing`，`assignments` 中相应位置记为 0。`reacquired` 记录重新观测到每个身份的源帧号。

## 误检与复核

[合成实验](../../../scripts/verify_qwen3_vl_occlusion.jl)的 4 段视频各有 32 帧，分辨率 160×128，帧率 4 fps。完全看不见黄色方块时，模型在 13 帧均返回 `[0,0,1000,1000]`，即覆盖整幅画面的框。只靠位置预测时，交叉组出现分配歧义，同时遮挡组则超出距离上限。

观察到上述问题后增加了可选的固定尺度过滤。以首帧两个检测框的面积为依据，丢弃小于最小面积 1/4 或大于最大面积 4 倍的框，并在 `discarded` 中保留它们在原回答中的序号。它不适合剧烈缩放的场景，默认关闭。这里报告的是在相同样例上的修复与回归，未用未见过的视频证明泛化。

[离线重放](../../../scripts/replay_qwen3_vl_occlusion.jl)仅接收原始记录。[独立评分](../../../scripts/score_qwen3_vl_occlusion.py)先核对视频、重新解析原文、重算预测和身份分配，再基于首帧固定的真值匹配评估后续轨迹。帧号从 0 开始。

| 场景 | 缺失帧 | 恢复帧 | 结果 |
| --- | --- | --- | --- |
| 分时遮挡 | A 为 14–16，B 为 22–23 | A 为 17，B 为 24 | 两目标均恢复 |
| 同时消失 | 13–15 | 16 | 两目标均恢复 |
| 遮挡期间同一高度交叉 | 14–17 | 18 | 左右位置互换，身份不变 |
| 连续缺失过长 | 12–17 | 不输出 | 第 5 个连续缺失点超过上限 |

前三段共有 173 个可见位置和 19 个不可见位置。可见时均有对应检测，不可见时没有回填。6 次重现全部在第一帧可见时恢复，身份互换 0 次。直接用跟踪命令运行交叉视频的轨迹与离线复核一致。合成视频使用匀速运动与完全遮挡，尚未覆盖隐藏期间掉头、真实双目标交叠、目标进出和持续移动的相机。

## 复现

使用 [Chapter 157](chapter157_qwen3_vl_long_video.md) 的 `JL`、`M`、`OUT`。Python 评分器需要 `ffprobe`，可用 `LIFEAI_FFPROBE` 指定。DSW 归档中提供了使用已有 Julia FFMPEG_jll 依赖的启动器。

```bash
E=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-166-167.k9dwb0d6
export LIFEAI_FFPROBE="$E/ffprobe"
"${JL[@]}" scripts/verify_qwen3_vl_occlusion.jl "$M" "$OUT/occlusion"
"${JL[@]}" scripts/replay_qwen3_vl_occlusion.jl "$OUT/occlusion" "$OUT/replay.json"
python3 scripts/score_qwen3_vl_occlusion.py "$OUT/occlusion" --replay "$OUT/replay.json"
"${JL[@]}" scripts/track_qwen3_vl_occlusion_cuda.jl "$M" "$OUT/occlusion/cross.mp4" \
  "yellow square" "$OUT/cross-result.json" 4
```

最后一个参数是面积倍数，省略即可禁用过滤。命令要求英文单数目标名以及一个尚不存在的输出文件。对任意长度视频最多均匀抽取 32 帧，因此允许缺失的时间跨度取决于采样间隔。
