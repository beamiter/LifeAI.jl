# Chapter 177 — 从像素到 VAE 潜变量的扩散训练

[Episode 14](README.md) · [训练示例](../../../examples/diffusion.jl) · [Lux 接口](../../../src/generation/diffusion_models.jl) · [集成测试](../../../test/episodes/episode14_diffusion_models/chapter177_diffusion_pipeline/test_diffusion_pipeline.jl)

## 先固定一批噪声

模型训练同时涉及初始化、图片、时步和噪声四类随机性。下面在求导前构造批次，固定噪声和时步。这样可以把更新前后的损失放在同一批输入上比较。真实训练的每次更新都会重新抽取时步和噪声。

```julia
using LifeAI, Lux, Random
import Optimisers, Zygote

rng = Xoshiro(177)
schedule = cosine_diffusion_schedule(16)
model = UNet(; base_channels=4, time_dim=8)
ps, st = Lux.setup(rng, model)
opt = Optimisers.setup(Optimisers.Adam(0.003f0), ps)
images = 2f0 .* rand(rng, Float32, 8, 8, 1, 4) .- 1f0
batch = ddpm_training_batch(rng, schedule, images)
(loss, st), grads = Zygote.withgradient(ps) do params
    ddpm_loss(model, batch, params, st)
end
opt, ps = Optimisers.update(opt, ps, only(grads))
updated_loss, _ = ddpm_loss(model, batch, ps, Lux.testmode(st))
@assert isfinite(loss) && isfinite(updated_loss)
```

时间步从 1 开始。对宽度为 `d` 的嵌入，令 `h = d ÷ 2`，每个时间步使用频率 `10000^(-k/h)`，其中 `k = 0, …, h-1`。时间步直接乘以频率得到相位。输出先排列余弦，再排列正弦，奇数宽度在末行补零。时间编码的形状为 `(d, 批次)`。网络从同一组时间特征学习各自的条件投影。

## 用训练参数反向采样

```julia
denoise = diffusion_denoiser(model, ps, st)
initial = randn(rng, Float32, size(images))
sample = ddpm_sample(Xoshiro(17), schedule, denoise, initial; clip_sample=true)
replay = ddpm_sample(Xoshiro(17), schedule, denoise, initial; clip_sample=true)
@assert sample == replay
```

采样回调始终从同一个推理状态开始。固定模型、初始噪声和计算环境后，DDPM 还需要重放每一步的随机数。确定性 DDIM 只需重放所选的时步序列。Lux 可能将输入提升到参数精度。训练时适配接口保留较高精度，采样时则将预测转回输入精度，保持整条链的张量类型一致。

## 训练两条路径

[完整示例](../../../examples/diffusion.jl)使用随机位置和亮度的横条、竖条图像。训练集 32 张，留出集 16 张。两个去噪网络分别用 Adam 全批次更新 60 次，学习率为 0.003。训练前后评估使用同一组留出图片、噪声与时步。

- 像素路径将灰度值由 `[0, 1]` 映射到 `[-1, 1]`。U-Net 预测噪声，反向采样的每一步都将干净样本估计裁剪到这个区间，最终再映射回灰度值。
- 潜变量路径先训练一个小型 VAE，然后冻结参数，取编码器给出的后验均值。逐通道均值与标准差只从训练集估计，留出集沿用相同的变换。DiT 预测速度，采样时无需将潜变量裁剪到像素区间。生成后先还原潜变量的尺度，再解码并对输出取 sigmoid。

横条与竖条的类别分别为 1 和 2。训练时每个标签独立地以 15% 概率改为 0，供 DiT 学习空条件。生成时依次指定 `[1, 2, 1, 2]`，引导强度为 1.5。DDIM 使用 `16:-2:2` 共 8 个时步，每步分别计算条件预测与空条件预测。

在 Julia 中可直接取得两组采样结果。

```julia
include("examples/diffusion.jl")
result = DiffusionExample.main()
@assert size(result.pixel_samples) == size(result.latent_samples) == (8, 8, 1, 4)
```

## 固定留出集上的误差

以下均方误差来自 Julia 1.12.6、CPU Float32、单线程 OpenBLAS 下的默认示例。图像与扩散过程的随机种子为 177，VAE 初始化沿用第 172 章的种子 172。

| 模型 | 留出集上的评估目标 | 初始化 | 60 次更新后 |
| --- | --- | ---: | ---: |
| U-Net | 图像空间的噪声 | 1.03790 | 0.42907 |
| VAE | 解码后的灰度值 | 0.21687 | 0.01264 |
| DiT | 标准化潜空间的速度 | 1.03261 | 0.95600 |

## 验证范围

留出误差用于检查各自的训练流程。噪声、速度和像素重建的目标与尺度各不相同，不能按数值大小给三个模型排名。测试另行检查跳步采样的确定性、类别引导、批次独立性、图块还原和梯度。生成图片的视觉质量与类别命中率尚未评估。
