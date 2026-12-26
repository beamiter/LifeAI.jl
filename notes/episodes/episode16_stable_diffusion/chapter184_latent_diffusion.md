# Chapter 184 — 在 VAE 潜空间训练文本条件扩散

[Episode 16](README.md) · [潜空间训练](../../../src/generation/stable_diffusion.jl) · [推理](../../../src/generation/text_to_image.jl) · [测试](../../../test/episodes/episode16_stable_diffusion/chapter184_latent_diffusion/test_latent_diffusion.jl)

[潜空间扩散论文](https://arxiv.org/abs/2112.10752)将感知压缩与生成分开。VAE 负责图像和空间潜变量之间的转换，文本编码器为每个词元产生上下文，带交叉注意力的 U-Net 在压缩表示上去噪。本章用 LifeAI 的模型搭建 Stable Diffusion 风格的训练和生成流程。这里的网络尺寸、分词器、权重格式和官方模型各自独立。

## 组装三个模型

下面用两个 8×8 RGB 输入展示接口。VAE 的隐藏层只有一级，宽和高各减半，潜变量为 4×4×2。U-Net 的 `image_size` 与 `in_channels` 由这个形状决定。交叉注意力的 `context_dim` 取 CLIP 文本层的宽度，图文检索投影 `embed_dim` 可单独选择。

```julia
using LifeAI, Lux, Random

rng = Xoshiro(184)
tok = ByteTokenizer()
clip = CLIP(; vocab_size=vocab_size(tok), max_length=16,
            image_size=8, patch_size=4, d_model=8, num_heads=2,
            num_layers=1, embed_dim=6)
vae = VAE((8, 8, 3), 2; hidden_dims=(8,))
unet = TextUNet(; image_size=4, in_channels=2, context_dim=clip.d_model,
                base_channels=4, time_dim=8, num_heads=2)
schedule = cosine_diffusion_schedule(8)
base = StableDiffusion(tok, clip, vae, unet, schedule; prediction_type=:velocity)
vp, vs = Lux.setup(rng, vae)
cp, cs = Lux.setup(rng, clip)
dp, ds = Lux.setup(rng, unet)
ps = (; vae=vp, clip=cp, denoiser=dp)
st = (; vae=vs, clip=cs, denoiser=ds)
```

示例参数随机初始化，用于核对形状和控制随机数。实际训练时先用图像重建和 KL 散度训练 VAE，再用图文对比损失训练 CLIP，或传入已经训练好的参数与状态。扩散阶段冻结这两个编码器，更新 `ps.denoiser`。

## 缓存后验和文本特征

```julia
images = rand(rng, Float32, 8, 8, 3, 2)
captions = ["白云", "山间小路"]
cache = latent_diffusion_cache(base, images, captions, ps, st)
@assert size(cache.mean) == size(cache.logvar) == (4, 4, 2, 2)
@assert size(cache.tokens, 3) == 3
stats = latent_diffusion_stats(cache; sample_posterior=true)
pipe = StableDiffusion(tok, clip, vae, unet, schedule;
                       prediction_type=:velocity, stats...)
```

缓存保存未标准化的后验均值和对数方差。CLIP 额外编码一次空字符串，最后一列保留可见的起止标记。训练时可按索引打乱图文对，也可以将某条文字替换为空条件。改变输入、数据增强、分词器、截断策略或编码器权重后都要重新编码。更改标准化参数、时间步日程或预测目标时可以复用原缓存。

`latent_diffusion_stats` 在高、宽、批次三个轴上计算各通道的总体均值和标准差。默认用后验均值作为潜变量。若训练时从高斯后验采样，校准和构造批次都应设置 `sample_posterior=true`。此时用全方差公式计算各通道方差。

```text
Var(z) = Var(μ) + E[exp(logvar)]
```

整个训练集可用生成器逐批送入 `latent_diffusion_stats`。每批只合并计数、均值和离均差平方和，最后一个小批次按实际元素数量计权。标准差下限由 `min_std` 控制。校准仅使用训练数据，推理和验证共享同一组统计量。若采用预先约定的固定乘数 s，可设 `latent_mean=0, latent_std=inv(s)`，使标准化等价于将潜变量乘以 s。

## 从后验采样并构造训练目标

```julia
batch = latent_diffusion_batch(Xoshiro(185), pipe, cache;
    indices=[2, 1], conditioning_dropout=0.1, sample_posterior=true)
loss, next = ddpm_loss(pipe.denoiser, batch, ps.denoiser, st.denoiser;
                       condition=batch.condition)
@assert size(batch.noisy) == size(batch.target) == (4, 4, 2, 2)
@assert isfinite(loss)
```

给定随机数发生器，先按需抽取后验噪声，再将潜变量逐通道标准化。随后为每张图独立抽取扩散时间步和高斯噪声，按 `prediction_type` 得到噪声、干净潜变量或速度目标。最后按 `conditioning_dropout` 独立丢弃文本，`batch.dropped` 标记哪些位置改用了空提示词。丢弃概率为 0 或 1 时无需额外抽样。也可直接调用 `latent_diffusion_batch(rng, pipe, images, captions, ps, st)`，这条路径每次都会重新编码图文对。

## 反向采样并解码

```julia
noise = randn(Xoshiro(186), Float32, 4, 4, 2, 2)
result = text_to_image(rng, pipe, captions, ps, st;
    sampler=:ddim, timesteps=[8, 6, 4, 2], guidance_scale=1.5f0,
    initial_noise=noise)
@assert size(result) == size(images)
@assert all(x -> 0 <= x <= 1, result)
```

推理复用[第 181 章](../episode15_text_to_image/chapter181_text_to_image.md)的正负提示词、无分类器引导和随机数重放接口。DDIM 支持严格递减的跳步序列，DDPM 使用完整日程。潜变量可能超出像素区间，因此采样时关闭像素裁剪。最后先将结果乘以训练标准差并加回均值，再送入 VAE 解码器，对 Bernoulli 重建的 logits 取 sigmoid。测试用逐步手算的文本引导和独立解码结果核对这条路径。
