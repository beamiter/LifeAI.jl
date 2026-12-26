# Episode 14 — 扩散模型

> 状态 Open

本卷用两种去噪网络完成同一项任务。给定加噪后的图像或潜变量，以及每个样本的时间步，网络预测噪声、干净样本或速度。训练时可以直接从干净样本跳到任意时间步，生成时再从噪声逐步还原。

1. [Chapter 174 — DDPM 去噪训练与 DDIM 跳步采样](chapter174_ddpm.md) 推导训练目标，说明如何重放噪声、加权损失和反向采样。
2. [Chapter 175 — 时间条件 U-Net 去噪器](chapter175_unet.md) 通过多分辨率卷积和跳跃连接保留局部信息。
3. [Chapter 176 — 扩散 Transformer](chapter176_dit.md) 用双向图块注意力、adaLN-Zero 和类别嵌入预测去噪目标。
4. [Chapter 177 — 从像素到 VAE 潜变量的扩散训练](chapter177_diffusion_pipeline.md) 训练两种网络并采样，检查结果能否解码回图像。

## 运行示例

在仓库根目录运行[训练脚本](../../../examples/diffusion.jl)。脚本用 CPU 生成合成数据，无需下载模型或图片。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. examples/diffusion.jl
```

| 去噪网络 | 训练输入（高 × 宽 × 通道） | 预测目标 | 采样 |
| --- | --- | --- | --- |
| U-Net | 8 × 8 × 1 灰度图 | 噪声 | 16 步 DDPM，裁剪干净图估计 |
| DiT | 4 × 4 × 2 标准化后验均值 | 速度 | 8 步 DDIM，类别引导后经 VAE 解码 |

两条路径共用[时间嵌入](../../../src/core/diffusion_time.jl)和 [Lux 适配接口](../../../src/generation/diffusion_models.jl)。DiT 沿用[第 171 章](../episode12_vision_transformers/chapter171_vision_transformer.md)的分块顺序，潜变量来自[第 172 章](../episode13_latent_models/chapter172_autoencoders.md)的卷积 VAE。当前验证范围为小型 CPU 模型。真实图像、生成质量、GPU 训练与预训练权重兼容性仍需单独评估。
