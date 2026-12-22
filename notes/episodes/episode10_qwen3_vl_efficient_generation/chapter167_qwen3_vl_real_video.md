# Chapter 167 — 两段实拍视频的逐帧定位与首帧校准

[Episode 10](README.md) · 2026-12-22 Closed · [逐帧框、误差与校准参数](../../../benchmark_results/qwen3_vl_real_video/summary.json)

## 数据与问题

使用 [OpenCV 跟踪测试数据](https://github.com/opencv/opencv_extra/tree/10e19c33c276d7a5f551120ff3e27e158eb22bea/testdata/cv/tracking)中的 David 和 FaceOcc2 视频及标注，来源见 [数据说明](https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/tracking/README.md)。[下载脚本](../../../scripts/fetch_qwen3_vl_real_video.py)固定了版本，验证两个 WebM、两份标注和两份起始帧配置的 SHA-256。文件保存在仓库外，复测可用相同脚本取得。

两段视频均为 320×240、25 fps。[David](https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/tracking/david/david.yml) 共 770 帧，标注从第 300 帧开始。[FaceOcc2](https://raw.githubusercontent.com/opencv/opencv_extra/4.x/testdata/cv/tracking/faceocc2/faceocc2.yml) 共 812 帧，标注从第 1 帧开始。从各自标注区间均匀选取 32 帧，首尾均包含，程序内部源帧号从零开始。

[实拍推理脚本](../../../scripts/verify_qwen3_vl_real_video.jl)只给模型当前图像与相同的面部定位提示。每批 4 张独立图像，每张最多生成 64 枚 token。比较原分辨率和最近邻放大两倍，每档再比较 BF16 与 Float32 视觉塔，文本解码和 K/V 始终使用 BF16。没有给模型输入历史框或标注。这是逐帧定位实验，不计算目标身份，也不代表整套 OTB 的跟踪成绩。

## 不使用标注初始化

[独立评分器](../../../scripts/score_qwen3_vl_real_video.py)从模型原文重解析坐标，并核对输入、源帧号、提示与哈希。将框坐标从 0–1000 换算到原图像素。标注按 x、y、宽、高读取。交并比（IoU）为交集面积除以并集面积。中心误差为原图像素欧氏距离。没有检测到的帧按 IoU 0 计，两个门槛都记失败。实际 256 次定位均返回可解析的框。

| 输入尺寸 | 视觉精度 | David 平均 IoU | FaceOcc2 平均 IoU | IoU 至少 0.5 | 中心误差至多 20 像素 |
| --- | --- | ---: | ---: | ---: | ---: |
| 原图 | BF16 | 0.268 | 0.419 | 7/64 | 54/64 |
| 原图 | Float32 | 0.266 | 0.415 | 8/64 | 52/64 |
| 放大两倍 | BF16 | 0.495 | 0.491 | 41/64 | 49/64 |
| 放大两倍 | Float32 | 0.501 | 0.492 | 43/64 | 48/64 |

同一批样本上，放大后整体框重叠度提高，但中心误差合格的帧数下降。以 BF16 为例，David 原尺寸有 28 帧中心误差合格，却没有一帧 IoU 达到 0.5。其预测框宽、高相对标注的中位倍数分别为 1.81 和 1.98。

## 允许一帧人工标注

这是单独的事后对照。使用标注区间第一帧，分别拟合宽高缩放比和相对预测框尺寸的中心偏移。将固定参数应用于剩余 31 帧，裁剪到图像边界。若首帧无效，校准分支整段计零。下表所有列均排除首帧，固定框基线每步都沿用首帧标注。

| 输入 / 视觉精度 | David 原始 → 校准 IoU | FaceOcc2 原始 → 校准 IoU |
| --- | ---: | ---: |
| 原图 / BF16 | 0.269 → 0.548 | 0.418 → 0.576 |
| 原图 / Float32 | 0.267 → 0.537 | 0.414 → 0.558 |
| 放大两倍 / BF16 | 0.492 → 0.681 | 0.490 → 0.476 |
| 放大两倍 / Float32 | 0.497 → 0.699 | 0.491 → 0.477 |
| 固定首帧框 | 0.275 | 0.578 |

David 受益于校准。FaceOcc2 上，固定首帧框的平均 IoU 高于全部校准组，放大后校准反而降低了平均 IoU。两段的内容、标注覆盖范围和目标尺度均有限，因此没有将校准或放大设为默认策略。

## 复现

使用 [Chapter 157](chapter157_qwen3_vl_long_video.md) 的 `JL`、`M` 和 `OUT`。归档目录为 `/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-166-167.k9dwb0d6/`，其中 `real/` 和 `real2/` 保存两种输入尺寸的原始回答。首次原图推理使用归档中的 `initial_real.jl`，当时尚未增加可选的放大参数，评分器将缺省值按 1 处理。

```bash
python3 scripts/fetch_qwen3_vl_real_video.py "$OUT/otb"
for scale in 1 2; do
  JULIA_CUDA_HARD_MEMORY_LIMIT=24GiB "${JL[@]}" scripts/verify_qwen3_vl_real_video.jl \
    "$M" "$OUT/otb" "$OUT/real-$scale" "$scale"
  python3 scripts/score_qwen3_vl_real_video.py "$OUT/otb" "$OUT/real-$scale" \
    > "$OUT/score-$scale.json"
done
python3 test/test_qwen3_vl_real_video.py
```
