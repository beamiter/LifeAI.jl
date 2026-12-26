# Chapter 173 — 向量量化、直通梯度和 VQ-VAE

[Episode 13](README.md) · [量化器与模型](../../../src/models/vector_quantizer.jl) · [训练示例](../../../examples/autoencoders.jl) · [测试](../../../test/episodes/episode13_latent_models/chapter173_vector_quantization/test_vector_quantization.jl)

## 把局部特征存成编号

`VectorQuantizer(d, k)` 维护一个 d 行、k 列的可学习码本。它为每个输入向量寻找欧氏距离最近的码本列。同距时选最小的 1 起始编号。对形状为 `(d, batch)` 的特征矩阵，每个样本返回一个编号。对形状为 `(height, width, d, batch)` 的特征图，每个空间位置返回一个编号。

```julia
using LifeAI, Lux, Random

rng = Xoshiro(173)
model = VQVAE((16, 24, 3), 4, 32; hidden_dims=(8, 16), chunk_size=16)
ps, st = Lux.setup(rng, model)
images = rand(rng, Float32, 16, 24, 3, 2)
out, _ = model(images, ps, st)
terms = vqvae_loss(out, images; beta=0.25f0)
ids, state = encode(model, images, ps, st)
@assert size(ids) == (4, 6, 2)
@assert all(i -> 1 <= i <= 32, ids)
reconstructed, _ = decode(model, ids, ps, state)
@assert reconstructed == out.reconstruction
```

编号与当前码本和解码器配套。更新权重后，同一编号对应的像素可能改变。训练过程中需要保留完整前向输出用于求导，推理时可以只保存编号。这个接口使用 Julia 整数数组，未做比特打包或熵编码。

## 计算和梯度

实现按 `chunk_size` 切分输入向量，复用一块形状为 `(码本大小, 分块长度)` 的距离矩阵。每个坐标先相减，再平方和累加。若将距离展开为平方范数与内积的差，Float32 会在接近的大数间丢失精度。例如，输入与码本都为 10000 和 10001 时，展开式曾返回 [1, 1]。直接计算得到正确的 [1, 2]。测试还覆盖跨批次、最后一个不足整组的分块和相等距离。

最近邻编号是离散选择。训练时通过三项损失分别控制梯度的去向。

- 重建项沿直通路径更新编码器和解码器。前向得到选中的码向量，反向向编码器传递上游梯度。
- 码本项将选中列拉向输入向量，输入端停止梯度。多个位置选择同一列时梯度累加。
- 承诺项将编码器输出拉向选中列，码本端停止梯度。默认权重为 0.25。

`vqvae_loss` 返回 `loss`、`reconstruction`、`codebook` 和 `commitment`。码本项与承诺项的数值相等，两者的梯度接收方不同。批次归约与[第 172 章](chapter172_autoencoders.md)一致。

训练示例中，16 张留出图片的 4×4 网格使用了 16 个码本条目中的 9 个。该实验没有学习离散编号的生成先验，实际使用时需要提供已编码的编号。

参考 [Neural Discrete Representation Learning](https://arxiv.org/abs/1711.00937)。
