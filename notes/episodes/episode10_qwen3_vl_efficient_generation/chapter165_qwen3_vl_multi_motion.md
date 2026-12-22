# Chapter 165 — 同色双目标定位、跨帧关联与折返检测

[Episode 10](README.md) · 2026-12-22 Closed · [逐帧误差与匹配记录](../../../benchmark_results/qwen3_vl_multi_motion/summary.json)

## 输入与验收

使用 Chapter 162 的四段同色双目标 MP4，每段 256 帧、8 fps，分辨率 128×96。两个黄色方块始终可见，位于高度不同的通道，彼此不遮挡。每段均匀抽 32 帧。相向组两个目标的水平位置交叉，视觉定位时不提供运动公式、源帧号或坐标。整个跟踪任务预期两个目标。

[定位脚本](../../../scripts/track_qwen3_vl_pairs_cuda.jl)按最近邻把图像放大 3 倍，每批 4 张，使用同一套 768 位置的静态缓存。Qwen3-VL-2B-Instruct BF16 先找出所有指定类别的物体，返回归一化至 0–1000 的 JSON 框。新接口 `parse_qwen3_vl_grounding_boxes(raw; expected_count=2)` 会拒绝重复框、数量不符、未知字段、非法坐标和重复 JSON 键。旧的单框入口继续拒绝多框响应。

[关联脚本](../../../scripts/qwen3_vl_pair_tracking.jl)在首帧按中心纵坐标、再按横坐标建立 A、B 两个身份。后续逐帧计算两种分配的欧氏位移和，选择总代价较小的分配。任一目标位移大于 550，或两种代价相差不足 10 时拒绝该轨迹。每隔一帧颠倒输入框顺序后重新关联，轨迹必须不变。

## 失败与复核

128 帧中，126 帧首次就得到两个不同的合法框。快速同向组的第 214、255 帧均重复输出了同一个框。只重新提问能恢复第 255 帧，首轮实验因此拒绝了整段快速轨迹。

最终版本重跑全部四段。首次不合格时，明确要求定位两个目标。若仍不合格，则在水平翻转后的同一张图上再问一次，把横坐标 `[x1,x2]` 还原为 `[1000-x2,1000-x1]`。第 214 帧在这一步返回两个有效框。若三次仍失败，脚本保留原始回答，拒绝输出完整轨迹。没有用真实位置或相邻帧插值补框。

## DSW 实测

[Python 评分器](../../../scripts/score_qwen3_vl_pairs.py)重新解析每条原始回答，独立执行镜像还原、两种分配、顺序扰动和折返匹配。身份评分以每帧预测框与两个真值的最小总距离一对一匹配为准。折返阈值沿用第 163 章的轴长 12%，方向必须相同，允许的时间误差为一个最大采样间隔，即 9 帧。

| 运动 | 首次双框有效 | 跨帧身份互换 | 水平折返匹配 | 两个目标的平均交并比 |
| --- | ---: | ---: | ---: | --- |
| 静止 | 32/32 | 0 | 无误报 | 0.494 / 0.598 |
| 慢速同向 | 32/32 | 0 | 4/4 | 0.629 / 0.571 |
| 快速同向 | 30/32 | 0 | 24/24 | 0.643 / 0.576 |
| 快速相向 | 32/32 | 0 | 24/24 | 0.706 / 0.641 |

256 个框平均中心误差 3.75 像素，最大误差 12.59 像素。52 次水平折返均匹配，无多报，最大时间偏差 4 帧（0.5 秒）。没有垂直折返误报。模型在 3 个采样帧中颠倒过目标输出次序，关联后的身份保持稳定。平均交并比为 0.607，定位仍有误差。该结果只覆盖两个分离的同类目标，未覆盖遮挡、同位置重叠、目标进出画面或移动相机。

## 复现

沿用 [Chapter 157](chapter157_qwen3_vl_long_video.md) 的 `JL`、`M` 和 `OUT`。本轮归档为 `/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-164-165.4VgF4Od1/`。其中 `tracks/` 保留仅重新提问的失败记录，`verified/` 保存带镜像复核的最终结果。

```bash
W=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-161-162.eCVA1Vn6
JULIA_CUDA_HARD_MEMORY_LIMIT=24GiB "${JL[@]}" scripts/track_qwen3_vl_pairs_cuda.jl \
  "$M" "$OUT/verified" "yellow squares" "$W"/pairs/{opposite_2,fast_2,slow_2,still_2}.mp4
python3 scripts/score_qwen3_vl_pairs.py "$OUT/verified" "$W/pairs/summary.json"
python3 test/test_qwen3_vl_pairs.py
```
