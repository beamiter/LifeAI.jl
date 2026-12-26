# Chapter 171 — 从图像分块到可训练的 ViT

[Episode 12](README.md) · [模型实现](../../../src/models/vision_transformer.jl) · [训练示例](../../../examples/vision_transformer.jl) · [回归测试](../../../test/episodes/episode12_vision_transformers/chapter171_vision_transformer/test_vision_transformer.jl)

本章要验证一个问题。现有的 Lux TransformerBlock 能否通过全图双向注意力学习图像类别，并同时输出每个局部区域的表示？

## 从像素到分类分数

对 32×48 的 RGB 图片使用 8×8 的图像块，每张图有 4 行、6 列，共 24 块。每块的 192 个数经同一线性层投影到 64 维。序列首位加入可学习的 CLS 词元，随后加入可学习的绝对位置编码。每个 TransformerBlock 使用 LayerNorm、双向多头自注意力和 GELU 前馈网络，两条分支各有残差连接。首位词元可以直接读取最后一个图像块。

```julia
using LifeAI, Lux, Random

rng = Xoshiro(171)
model = VisionTransformer(; image_size=(32, 48), patch_size=8, in_channels=3,
    d_model=64, num_heads=4, num_layers=2, num_classes=10)
ps, st = Lux.setup(rng, model)
images = rand(rng, Float32, 32, 48, 3, 2)
inference = Lux.testmode(st)
logits, _ = model(images, ps, inference)
features, _ = vit_features(model, images, ps, inference)

@assert size(logits) == (10, 2)
@assert features.grid_size == (4, 6)
@assert size(features.tokens) == (64, 25, 2)
@assert size(features.pooled) == (64, 2)
```

模型按高、宽、通道、批次接收浮点数组。单张图可以省略批次轴，输出保留大小为 1 的批次轴。对 UInt8 像素可以先执行 `Float32.(pixels) ./ 255f0`，在训练和预测时使用相同的归一化方法。分类输出是未经 softmax 的分数，模型从随机权重开始。

## 怎样取出局部表示

`vit_patchify(images, patch_size)` 按从左到右、从上到下的顺序排列图像块。块内每个通道先逐行读取，再切换通道。CLS 占用第一列，按 Julia 的 1 起始下标，图像块 `(row, col)` 对应的序列下标为 `1 + (row - 1) * cols + col`。

```julia
rows, cols = features.grid_size
patches = features.tokens[:, 2:end, :]
spatial = permutedims(reshape(patches, 64, cols, rows, :), (1, 3, 2, 4))
@assert size(spatial) == (64, 4, 6, 2)
@assert spatial[:, 2, 3, :] == features.tokens[:, 10, :]
```

- `vit_features` 跳过分类头，返回最后一次归一化后的全部词元、池化向量、网格尺寸以及更新后的 Lux 状态。
- 设置 `num_classes=nothing` 可以直接把模型当作编码器。默认 `pool=:cls` 选择首位词元，`pool=:mean` 对图像块求均值并排除 CLS。
- 默认只接受构造时的图像尺寸。设置 `interpolate_positions=true` 后，按新网格的高宽对二维位置表做双线性插值，保留原始 CLS 位置。3×2 与 2×3 网格即使块数相同也会区分。高度和宽度始终需要能被相应的块尺寸整除。
- `embedding_dropout` 控制位置编码相加后的随机失活。训练时传递更新后的状态，推理时使用 `Lux.testmode(st)`。默认值为 0。

## CPU 验证

```bash
julia --project=. test/episodes/episode12_vision_transformers/chapter171_vision_transformer/test_vision_transformer.jl
julia --project=. examples/vision_transformer.jl
```

默认构造器使用 ViT-B/16 的 224×224 输入、12 层、12 个注意力头、768 维表示和 1,000 类输出，共 86,567,656 个参数。测试通过 Lux 的参数量接口核对默认配置，数值对照和训练使用小模型。

测试用显式像素循环定义分块顺序，用独立矩阵运算逐头重算一层编码器，核对归一化后的词元与分类分数。修改末尾图像块会改变同一张图的 CLS 输出。梯度测试覆盖输入、图像块投影、CLS、插值位置表、注意力、前馈层、归一化层和分类头，并用中心差分核对一个输入像素的导数。

训练示例在 32 张有噪声的 8×8 灰度条纹图上训练单层模型，再在独立生成的 32 张图片上区分横条纹和竖条纹。Julia 1.12.6、CPU、固定种子 171 下，经过 30 次 Adam 更新，留出集交叉熵从 0.807 降至 0.0051，分类正确数从 12 增至 32。这个小实验只用于检查端到端学习流程。真实图像、预训练权重和 GPU 性能未在本章评估。

架构参考 [An Image is Worth 16x16 Words](https://arxiv.org/abs/2010.11929)。
