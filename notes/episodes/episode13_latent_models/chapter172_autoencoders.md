# Chapter 172 — 自编码器、变分推断和重参数化

[Episode 13](README.md) · [模型](../../../src/models/autoencoder.jl) · [分布与损失](../../../src/core/latent.jl) · [测试](../../../test/episodes/episode13_latent_models/chapter172_autoencoders/test_autoencoders.jl)

## 选择输入和模型

`Autoencoder(64, 8)` 把形状为 `(64, batch)` 的浮点矩阵编码为 `(8, batch)`，直接调用模型会返回重建结果和 Lux 状态。`VAE` 是 `VariationalAutoencoder` 的简写，编码器用两个独立的投影头给出均值和对数方差。两种模型都支持全连接与卷积结构。

图像使用 `(高, 宽, 通道, 批次)` 格式。每个隐藏层用 4×4 卷积将高宽减半，解码器按相反顺序用转置卷积逐级恢复尺寸。高宽必须能被 2 的层数次幂整除。瓶颈保留空间网格，最后一个构造参数表示潜变量通道数。

```julia
using LifeAI, Lux, Random

rng = Xoshiro(172)
model = VAE((16, 24, 3), 4; hidden_dims=(8, 16))
ps, st = Lux.setup(rng, model)
images = rand(rng, Float32, 16, 24, 3, 2)
out, next_state = model(images, ps, st)
terms = vae_loss(out, images; beta=0.1f0)
@assert size(out.latent) == (4, 6, 4, 2)
@assert isfinite(terms.loss)

inference = Lux.testmode(next_state)
posterior, state = encode(model, images, ps, inference)
reconstructed, state = decode(model, posterior.mean, ps, state)
@assert reconstructed == first(model(images, ps, inference)).reconstruction
generated, state = sample_vae(model, ps, state; batch_size=3)
@assert size(generated) == (16, 24, 3, 3)
```

## 梯度与随机状态

给定均值 μ、对数方差 ℓ 和标准正态噪声 ε，重参数化计算 `μ + exp(ℓ / 2) .* ε`。网络将 ℓ 限制在 [-20, 20]。随机数发生器保存在 Lux 状态中。训练时传递返回的新状态可以得到新噪声。复用旧状态可以重放同一次采样。单独调用 `encode` 不消耗随机数。

`Lux.testmode` 使用后验均值。显式传入 `noise` 会覆盖训练或推理模式的默认选择，并保留采样器状态。先验生成 `sample_vae` 从标准正态分布抽样，即使在推理模式下也会推进随机状态。

```julia
noise = randn(rng, Float32, size(posterior.mean))
fixed, replay_state = model(images, ps, inference; noise)
@assert fixed.latent == reparameterize(posterior.mean, posterior.logvar, noise)
@assert replay_state.sampler === inference.sampler
```

## 损失与验证

`vae_loss` 返回总损失、重建项和 KL 散度。总损失为重建项加 `beta` 倍 KL 散度。对角高斯与标准正态分布的 KL 每个坐标贡献 `(μ² + expm1(ℓ) - ℓ) / 2`。这些函数也可单独调用。

- `likelihood=:gaussian` 假设单位方差，去掉常数后为平方误差的一半。
- `likelihood=:bernoulli` 接受 [0, 1] 内的目标和原始 logits。损失内部使用稳定的 softplus 计算。展示像素概率时再对输出应用 sigmoid。
- 先对每个样本内的所有坐标求和。`reduction=:mean` 在样本间取平均，`:sum` 求和，`:none` 返回逐样本向量。

测试对照了高斯分布的解析公式与梯度，检查训练和推理时的随机数行为，并确认一次小步更新能降低固定噪声下的目标。[训练示例](../../../examples/autoencoders.jl)也将后验均值送入扩散过程，再用已知噪声还原，验证接口与形状。[第 177 章](../episode14_diffusion_models/chapter177_diffusion_pipeline.md)在这个接口上训练 DiT，并用 DDIM 采样和 VAE 解码。

参考 [Auto-Encoding Variational Bayes](https://arxiv.org/abs/1312.6114)。
