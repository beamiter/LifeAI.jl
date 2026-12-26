# Chapter 183 — 在多层 U-Net 中读取提示词

[Episode 16](README.md) · [文本条件 U-Net](../../../src/models/text_unet.jl) · [共享卷积与采样层](../../../src/models/unet.jl) · [回归测试](../../../test/episodes/episode16_stable_diffusion/chapter183_text_unet/test_text_unet.jl)

在去噪的同一时间步，同一块噪声可以对应不同的文字描述。如何让网络知道每个空间位置该读取哪些词？`TextUNet` 复用[第 175 章](../episode14_diffusion_models/chapter175_unet.md)的卷积残差块与跳跃连接，在每一级加入[交叉注意力](../episode15_text_to_image/chapter178_cross_attention.md)。空间特征生成查询，CLIP 逐词特征生成键和值。

## 一批潜变量，两种提示词

下面用随机初始化的模型检查形状和条件通路。两张输入共享噪声和时间步，一条提示词是“白猫”，另一条为空。空字符串保留起止标记。

```julia
using LifeAI, Lux, Random

rng = Xoshiro(183)
tokenizer = ByteTokenizer()
clip = CLIP(; vocab_size=vocab_size(tokenizer), max_length=16, image_size=16,
            patch_size=4, d_model=8, num_heads=2, num_layers=1, embed_dim=6)
cp, cs = Lux.setup(rng, clip)
condition, _ = clip_text_condition(clip, tokenizer, ["白猫", ""], cp, Lux.testmode(cs))
@assert size(condition.tokens) == (8, 8, 2)
@assert vec(sum(condition.mask; dims=1)) == [8, 2]

model = TextUNet(; image_size=(4, 6), in_channels=2, context_dim=clip.d_model,
                 base_channels=4, channel_mults=(1, 2), time_dim=8, num_heads=2)
ps, st = Lux.setup(rng, model)
x = repeat(randn(rng, Float32, 4, 6, 2, 1), 1, 1, 1, 2)
prediction, st = model((x, 5, condition), ps, st)
@assert size(prediction) == size(x)
@assert !isapprox(prediction[:, :, :, 1], prediction[:, :, :, 2])
```

`image_size` 和 `in_channels` 取自进入去噪器的张量。使用空间 VAE 时，它们对应潜变量的高宽与通道数。文本侧的 `context_dim` 等于 CLIP 每个词元的特征宽度 `d_model`。上例中 `embed_dim=6` 只决定图文检索向量的宽度。

## 一次前向的空间变化

| 位置 | 高 × 宽 × 通道 | 每张图的查询数 | 操作 |
| --- | --- | ---: | --- |
| 编码器 | 4 × 6 × 4 | 24 | 时间调制卷积、交叉注意力，保留跳跃特征 |
| 瓶颈 | 2 × 3 × 8 | 6 | 下采样、时间调制卷积、二维位置编码、双向空间 Transformer、交叉注意力 |
| 解码器 | 4 × 6 × 4 | 24 | 转置卷积、拼接跳跃特征、时间调制卷积、交叉注意力 |
| 输出 | 4 × 6 × 2 | — | GroupNorm、SiLU 和线性卷积 |

每次交叉注意力前把空间轴展开成序列，按从左到右、从上到下的顺序排列。归一化后的查询独立选择可见词元，再将注意力输出加回原序列并恢复空间布局。`mask` 形状为 `(词元数, 批次)`，`true` 表示有效，纯无填充批次可传 `nothing`。不同图片之间的词元互不可见。只在瓶颈执行全局空间自注意力，可缩小随空间位置数平方增长的注意力矩阵。

有 L 级分辨率时，高宽均须能被 `2^(L-1)` 整除。各级宽度由 `base_channels` 乘以 `channel_mults` 中对应的倍率得到，并须同时被 `groups` 和 `num_heads` 整除。瓶颈的固定二维正余弦特征还要求其宽度被 4 整除。

## 训练目标与验证

```julia
schedule = cosine_diffusion_schedule(12)
batch = ddpm_training_batch(rng, schedule, x; prediction_type=:velocity)
loss, st = ddpm_loss(model, batch, ps, st; condition)
@assert isfinite(loss)
```

这里把随机张量当作训练输入验证损失。实际训练需使用同一批图像的 VAE 表示和描述，采样时沿用训练时的预测目标及潜变量变换。模型可接收整批共享的时间步，也可接收每张图一个时间步的向量。无分类器引导需要在训练时让模型见过空条件。

测试把解码器交叉注意力的查询投影置零，此时每个查询对可见词元的权重应当均匀，可以用显式求均值和投影核对结果。另有测试比较去填充的单张输出和批量输出，检查掩码位置的梯度为零，并用中心差分验证有效词元的梯度。这里演示的是可训练的紧凑架构，外部 Stable Diffusion 权重需要另行适配。
