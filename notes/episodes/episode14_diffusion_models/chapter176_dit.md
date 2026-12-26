# Chapter 176 — 用 DiT 对图像块去噪

[Episode 14](README.md) · [模型实现](../../../src/models/dit.jl) · [训练示例](../../../examples/diffusion.jl) · [回归测试](../../../test/episodes/episode14_diffusion_models/chapter176_dit/test_dit.jl)

DiT（Diffusion Transformer）让每个图像块读取整张图的信息，并根据扩散时步和可选的图像类别预测每个像素的去噪目标。它也可以处理 VAE 产生的潜变量，这时要把 `image_size` 和 `in_channels` 设为潜变量的空间尺寸与通道数。

## 一批带条件的训练数据

下面用随机张量检查训练接口。两张输入都是 8×12 的双通道图像，分别使用第 2 步和第 17 步的噪声强度。第一张带有类别 3，第二张丢弃类别，使用空条件。

```julia
using LifeAI, Lux, Random

rng = Xoshiro(176)
model = DiT(; image_size=(8, 12), patch_size=(4, 3), in_channels=2,
    d_model=32, num_heads=4, num_layers=2, time_dim=16, num_classes=5)
ps, st = Lux.setup(rng, model)
schedule = linear_diffusion_schedule(1000)
clean = randn(rng, Float32, 8, 12, 2, 2)
noise = randn(rng, Float32, size(clean))
batch = ddpm_training_batch(schedule, clean, noise, [2, 17])
labels = [3, 0]
prediction, st = model((batch.noisy, batch.timesteps, labels), ps, st)
loss = ddpm_loss(prediction, batch.target)
@assert size(prediction) == size(clean)
@assert all(iszero, prediction) && isfinite(loss)
```

输入是按高、宽、通道、批次排列的浮点数组，单张图也保留批次轴。时步可以是整个批次共用的正整数，也可以是每张图一个整数的向量。训练和采样时必须选用相同的预测目标。上例使用默认的 `:epsilon` 预测噪声，也可以用 `:sample` 预测干净输入或用 `:velocity` 预测速度。

## 时步怎样改变图像块

1. `vit_patchify` 将每张图切成 2 行 4 列，每块有 4×3×2 个数。线性投影后，序列形状为 `(32, 8, 2)`。每块加上固定的二维正余弦位置编码，前半维编码列，后半维编码行。位置表保存在 Lux 状态中。模型宽度须同时被 4 和注意力头数整除，图像高宽须分别被块的高宽整除。
2. `diffusion_timestep_embedding` 生成正余弦时间特征，经过两层投影后与可选的类别嵌入相加。每个 Transformer 块将条件经 SiLU 和线性层映射成六个向量，分别给双向注意力和 GELU 前馈网络提供偏移、缩放和门控。同一张图的所有块共享这些向量。
3. 每条残差分支先计算 `h = LayerNorm(x) .* (1 .+ scale) .+ shift`，再计算 `x .+ gate .* branch(h)`。LayerNorm 沿特征轴归一化，关闭自身的可学习仿射变换。最后一层根据条件调整归一化结果，再投影回每块的 24 个数，用 `vit_unpatchify` 还原空间布局。

adaLN-Zero 将每块的条件投影、末端条件投影和输出层的权重与偏置初始化为零。因此每个残差块初始执行恒等映射，整网首次预测全零。第一次反向传播时，去噪损失的梯度只能更新输出层。输出层权重离开零后，梯度才能向前传递。回归测试还显式打开门控，用独立矩阵运算核对非零预测，并以有限差分检查输入梯度。

## 无分类器引导

`num_classes=nothing` 时直接调用 `model((x, t), ps, st)`。设为正整数 `K` 后，标签为 `1:K`，用标量广播到整批或按图传入向量。标签 0 或省略标签时选择单独学习的空条件。训练时由调用者随机将一部分类别改为 0，使模型同时学习有条件和无条件预测。

用 `diffusion_denoiser` 构造采样回调后，采样器会得到 `空条件预测 + 引导强度 × (类别预测 - 空条件预测)`。引导强度为 0 时使用空条件预测，为 1 时使用指定类别预测。示例沿用上面的初始参数，只检查回调能否运行，生成有意义的图像需要训练后的权重。

```julia
guided = diffusion_denoiser(model, ps, st; labels=3, guidance_scale=1.5f0)
generated = ddim_sample(schedule, guided, noise; timesteps=[1000, 750, 500, 250, 1])
@assert size(generated) == size(noise) && all(isfinite, generated)
```

原论文为 Peebles 与 Xie 的 [Scalable Diffusion Models with Transformers](https://arxiv.org/abs/2212.09748)。
