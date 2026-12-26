# Chapter 175 — 时间条件 U-Net 去噪器

[Episode 14](README.md) · [模型](../../../src/models/unet.jl) · [时间嵌入](../../../src/core/diffusion_time.jl) · [测试](../../../test/episodes/episode14_diffusion_models/chapter175_unet/test_unet.jl)

## 同一批图可以处在不同时间步

扩散训练中，每张图的加噪程度可以不同。调用 `model((x, t), ps, st)` 时，`x` 是形状为 `(高, 宽, 通道, 批量)` 的浮点张量，`t` 是从 1 开始的整数。传入一个整数让整批共享时间步，传入长度等于批量的整数向量则逐图指定。

```julia
using LifeAI: UNet
using Lux, Random

rng = Xoshiro(175)
model = UNet(; in_channels=1, base_channels=4, time_dim=8)
ps, st = Lux.setup(rng, model)
x = randn(rng, Float32, 8, 12, 1, 2)
prediction, st = model((x, [1, 5]), ps, st)
@assert size(prediction) == size(x)
changed, _ = model((x, [6, 5]), ps, st)
@assert !isapprox(changed[:, :, :, 1], prediction[:, :, :, 1])
@assert changed[:, :, :, 2] ≈ prediction[:, :, :, 2]
```

上例固定两张输入，只改变第一张图的时间步。GroupNorm 在每个样本内分组计算统计量，第二张图的预测保持不变。模型末层用线性卷积输出与输入同形的张量。用 DDPM 训练时，选择 `:epsilon`、`:sample` 或 `:velocity` 决定它要拟合噪声、干净样本还是速度。采样时沿用训练时的选择。

## 如何合并不同分辨率的特征

`UNet()` 默认使用 `in_channels=1`、`base_channels=32`、`channel_mults=(1, 2)`、`time_dim=4 * base_channels` 和 `groups=1`。每一级通道数等于基础通道数乘以该级倍率，且必须能被分组数整除。设分辨率有 L 级，要求 L 至少为 2，高和宽都能被 `2^(L - 1)` 整除。

上例中，图像依次经过下列变换，表中省略批量轴。

| 位置 | 高 × 宽 × 通道 | 操作 |
| --- | --- | --- |
| 编码器 | 8 × 12 × 4 | 输入卷积和残差块，保留高分辨率特征 |
| 瓶颈 | 4 × 6 × 8 | 4 × 4 卷积以步长 2 下采样，再经过残差块 |
| 解码器入口 | 8 × 12 × 8 | 4 × 4 转置卷积恢复分辨率，与保留的 4 通道特征拼接 |
| 解码器出口 | 8 × 12 × 4 | 残差块融合特征，捷径分支用 1 × 1 卷积对齐通道 |
| 预测 | 8 × 12 × 1 | GroupNorm、SiLU 和 3 × 3 输出卷积 |

每个残差块都接收时间条件。正弦和余弦嵌入先经过共享的两层全连接网络，各块再独立生成按通道的缩放量 γ 和偏移量 β。对第一次卷积后已归一化的特征 h，计算 `SiLU((1 + γ) * h + β)`，在同一通道的所有位置共享 γ 和 β，再做第二次卷积并加上捷径分支。

测试用合成数据检查编码器、瓶颈、解码器以及各处时间投影的梯度，还用中心差分核对一个输入坐标。这些检查验证计算和更新路径，生成质量需要用训练后的权重另行评估。
