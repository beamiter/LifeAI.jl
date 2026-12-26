# Chapter 180 — TextDiT 如何让图块读取提示词

[Episode 15](README.md) · [模型实现](../../../src/models/text_dit.jl) · [共用的 DiT 组件](../../../src/models/dit.jl) · [测试](../../../test/episodes/episode15_text_to_image/chapter180_text_dit/test_text_dit.jl)

[第 176 章的 DiT](../episode14_diffusion_models/chapter176_dit.md) 将图像类别和时间步编码成一个向量，同一张图的所有图块共享这个条件。TextDiT 保留提示词中每个位置的特征，让各图块用自己的查询向量决定需要读取哪些位置。

## 准备带掩码的文本条件

下面用第一条提示词表示竖条，第二条留空。空字符串仍然包含序列起始和结束标记，因此能参与注意力计算。空条件可用于训练和采样时的无分类器引导。

```julia
using LifeAI, Lux, Random

rng = Xoshiro(180)
tokenizer = ByteTokenizer()
clip = CLIP(; vocab_size=vocab_size(tokenizer), max_length=16, image_size=8,
            patch_size=2, in_channels=1, d_model=8, num_heads=2, num_layers=1,
            embed_dim=6)
cp, cs = Lux.setup(rng, clip)
condition, _ = clip_text_condition(clip, tokenizer, ["竖条", ""], cp, Lux.testmode(cs))
@assert size(condition.tokens) == (8, 8, 2)
@assert vec(sum(condition.mask; dims=1)) == [8, 2]
```

`ByteTokenizer` 将“竖条”编码为 6 个 UTF-8 字节，加入首尾标记后长 8。上下文宽度 `context_dim` 取自 CLIP 的文本层宽度 `d_model`。这里的检索向量只有 6 维，适合计算整句与整图的相似度。去噪器使用保留了位置轴的逐词特征。

## 在图块之间、图块与文字之间交换信息

```julia
model = TextDiT(; context_dim=clip.d_model, image_size=8, patch_size=2, in_channels=1,
                d_model=16, num_heads=2, num_layers=1, time_dim=16)
ps, st = Lux.setup(rng, model)
schedule = cosine_diffusion_schedule(16)
images = 2f0 .* rand(rng, Float32, 8, 8, 1, 2) .- 1f0
batch = ddpm_training_batch(rng, schedule, images; prediction_type=:velocity)
prediction, _ = model((batch.noisy, batch.timesteps, condition), ps, st)
loss, next = ddpm_loss(model, batch, ps, st; condition)
@assert size(prediction) == size(images)
@assert loss == ddpm_loss(prediction, batch.target)
```

一张 8×8 灰度图分成 16 个 2×2 图块。线性投影与二维位置编码给出形状为 `(16, 16, 2)` 的图像序列，三个轴依次对应特征、图块和批次。每一层执行以下计算。

1. 时间嵌入为每个样本生成缩放、偏移和残差增益。双向自注意力在图块之间传递信息。
2. [交叉注意力](chapter178_cross_attention.md)从归一化的图块生成查询，从文本特征生成键和值。每个头、每个图块独立地在可见文字位置上计算 softmax，结果通过残差加回图块。第二条提示词只有两个可见位置。
3. 按时间调制的前馈网络作用于融合后的各图块。下一层继续使用同一组文本特征。末层经过时间调制、线性投影及 `vit_unpatchify` 还原为图像或潜变量。

TextDiT 的自注意力和前馈分支使用接近 1 的初始残差增益，交叉注意力直接加回图块。输出头权重从标准差为 0.02 的正态分布采样，使第一步更新就能调整文本分支。训练去噪器并冻结文本编码器时，可在求导前提取并复用 `condition`。联合微调时，应将文本编码放入求导函数，并把文本塔参数列入优化目标。

## 如何检查文本条件确实生效

回归测试把带填充的批次与逐样本删除填充后的预测相比较。改变第一条提示词的可见特征，只应改变第一张图的输出。测试还检查所有被遮挡位置的梯度为零、可见位置的梯度符合中心差分，并验证一次参数更新能降低固定目标的误差。上面的随机参数示例只验证接口，生成可辨认的图像还需要训练。
