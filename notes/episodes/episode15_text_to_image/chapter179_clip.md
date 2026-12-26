# Chapter 179 — 用 CLIP 对齐图像与文本

[Episode 15](README.md) · [双塔模型](../../../src/models/clip.jl) · [回归测试](../../../test/episodes/episode15_text_to_image/chapter179_clip/test_clip.jl)

[第 171 章](../episode12_vision_transformers/chapter171_vision_transformer.md)的 ViT 已能把一张图像变成一个向量。要让一段文字可以检索图像，我们给它配一座独立的文本塔，再把图文向量各自投影到同一空间。在一个包含 N 对图文的批次里，图像 i 应该优先匹配第 i 段文字，反向查询时也一样。这就是 [CLIP](https://arxiv.org/abs/2103.00020) 的对比学习任务。

## 一个小批次

下面用三张图和三段已经分词的文字验证接口。ID 1 表示序列起点，2 表示终点，17 留作填充。这里给编号的含义只适用于这个例子，模型本身根据掩码找出每列最后一个有效位置。每个 ID 都要落在 `1:vocab_size` 内。

```julia
using LifeAI: CLIP, clip_encode_text, clip_encode_image, clip_loss
using Lux, Random
import Optimisers, Zygote

rng = Xoshiro(179)
model = CLIP(; vocab_size=17, max_length=6, image_size=8, patch_size=4,
             in_channels=1, d_model=8, num_heads=2, num_layers=1, embed_dim=6)
ps, st = Lux.setup(rng, model)
images = randn(rng, Float32, 8, 8, 1, 3)
ids = [1 1 1; 3 4 5; 2 6 7; 17 2 2]
mask = ids .!= 17
out, st = model((images, ids, mask), ps, st)
@assert size(out.logits) == (3, 3)
@assert isfinite(clip_loss(out.logits))
```

图像按高、宽、通道、批次排列，文本编号和布尔掩码按长度、批次排列。掩码每列从至少一个 `true` 开始，只有右端可以是 `false`。文本塔为词元嵌入加上可学习的绝对位置向量，依次经过因果 Transformer 和最终的 LayerNorm。因果注意力使有效前缀看不到右侧填充值。相应地，每段文字的最后一个有效词元可以看到整段文字。通常在此放置结束标记。

## 双向检索和对比学习

视觉塔使用双向注意力处理图块，读取最后一层的 CLS 特征。两个无偏置线性投影分别把图像和文本从 `d_model` 维映射到 `embed_dim` 维。投影结果逐列做 L2 归一化，图文相似度为两列的内积。乘上可学习的逆温度就得到 `logits[i,j]`，行号 i 表示图像，列号 j 表示文本。初始温度默认为 0.07，逆温度上限为 100。

`clip_loss` 对每行做一次以相同行号为目标的交叉熵，再对每列重复这个操作，最后取两个方向的平均。计算使用稳定的 log-softmax，归一化和损失至少用 Float32。训练批次需要一一对应的配对，只有一对样本时损失恒为零。如果同一批次中有多段完全相同的描述，普通对角线目标会把其他同义配对也视为负样本。构造批次时要留意这一点。

```julia
opt = Optimisers.setup(Optimisers.Adam(0.003f0), ps)
(loss, st), gradients = Zygote.withgradient(ps) do params
    output, next = model((images, ids, mask), params, st)
    clip_loss(output.logits), next
end
opt, ps = Optimisers.update(opt, ps, only(gradients))
```

在 Julia 1.12.6、CPU Float32、单线程 OpenBLAS 上，沿用上面的随机种子与固定批次，重复更新 30 次后，对比损失从 2.85436 降至 0.00250。相似度矩阵每行和每列的最大值都落在对角线上。这只检验了模型能否记住三对样本。要评估泛化，需要另外收集未参与训练的图文对。

## 给扩散网络的逐词条件

检索可以独立运行任一塔，允许图像数量和候选文本数量不同。扩散网络还需要每个位置的语义特征。`clip_encode_text` 同时给出这两种表示。

```julia
state = Lux.testmode(st)
text, state = clip_encode_text(model, ids, mask, ps, state)
image, state = clip_encode_image(model, images[:, :, :, 1], ps, state)
cosines = image' * text.embedding
@assert size(cosines) == (1, 3)
@assert size(text.tokens) == (8, 4, 3)
@assert all(iszero, text.tokens[:, 4, 1])
```

`text.embedding` 每列是一段文字的全局向量。`text.tokens` 保留每个位置的上下文，维度为 `(d_model, 长度, 批次)`。把它和原掩码一起交给[交叉注意力](chapter178_cross_attention.md)，不同图块就能分别关注描述中的不同词元。填充位的特征已经置零，但在 softmax 中仍需遮挡，否则它们会分走注意力权重。

这里的合成输入只用于检查公式与梯度。本实现从随机参数训练，不附带预训练的词表或权重。回归测试检查了右填充、前缀因果性、末词元汇聚、手算对比损失与导数，以及优化更新能否降低固定批次上的损失。
