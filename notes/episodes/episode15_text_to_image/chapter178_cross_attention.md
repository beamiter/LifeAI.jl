# Chapter 178 — 让图像块读取文本的交叉注意力

[Episode 15](README.md) · [模型](../../../src/core/cross_attention.jl) · [测试](../../../test/episodes/episode15_text_to_image/chapter178_cross_attention/test_cross_attention.jl)

图像块序列的长度由图像分辨率和分块大小决定，文本序列的长度由提示词决定。交叉注意力让每个图像位置都能独立选择有用的文本内容。输入包含两条序列，输出保留图像序列的形状，可以直接接回残差分支。

## 两种序列的形状

下面模拟两张图，每张图有 6 个图像块，每块有 8 个特征。文本编码器为每个词元输出 5 个特征。两条提示分别有 2 和 4 个有效词元。

```julia
using LifeAI: CrossAttention
using Lux, Random

rng = Xoshiro(178)
layer = CrossAttention(8, 5, 2)
ps, st = Lux.setup(rng, layer)
patches = randn(rng, Float32, 8, 6, 2)
text = randn(rng, Float32, 5, 4, 2)
valid = Bool[1 1; 1 1; 0 1; 0 1]
features, st = layer((patches, text, valid), ps, st)
@assert size(features) == size(patches)
```

图像特征、文本特征都按 `(特征数, 序列长度, 批次)` 排列。掩码按 `(文本长度, 批次)` 排列，`true` 表示可见。省略掩码或传入 `nothing` 时，图像块可读取全部文本位置。分头发生在投影之后，因此只有图像特征数需要整除头数。构造时设置 `use_bias=false` 可以关闭四个投影的偏置。

## 一个注意力头如何选择文本

图像块经过查询投影得到 Q，文本通过各自的键和值投影得到 K、V。上例中每个头的特征宽度为 4。每个样本、每个头独立完成以下计算。

1. 用 `K' * Q / √4` 得到形状为 `(4, 6)` 的分数矩阵。矩阵的每一列对应一个图像块。
2. 将不可见词元所在行设为负无穷，沿文本轴做 softmax。每列有效权重之和为 1，所有图像块都能读取最后一个有效词元。
3. 用 V 乘权重矩阵，得到形状为 `(4, 6)` 的文本信息。拼接两个头，再做输出投影，就得到 `(8, 6)` 的图像块更新量。

这里使用 NNlib 的多头点积注意力。点积和 softmax 至少使用 Float32 精度。若输入只有一个可见词元，每个查询只能给它分配权重 1。要让不同空间位置在多个词元之间进行选择，文本编码器应保留词元级特征。

## 验证填充位置不会泄漏

```julia
padded = copy(text)
padded[:, 3:4, 1] .= NaN32
replayed, _ = layer((patches, padded, valid), ps, st)
@assert replayed == features
```

无效位置在键值投影之前清零，避免值向量与零权重相乘时出现 `0 × NaN`。投影后还要用掩码排除这些分数，防止填充词元分走概率。每条提示至少需要一个有效词元。无分类器引导使用空提示时，应保留文本编码器定义的有效起止词元。

测试先移除不可见词元，再用普通矩阵乘法逐头计算参考结果。反向传播检查包括被遮挡文本位置的零梯度、可见位置的有限差分，以及四个投影经过一次参数更新后的损失变化。
