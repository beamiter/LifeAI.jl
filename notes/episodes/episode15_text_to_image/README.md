# Episode 15 — 从文本到图像

> 状态 Open

同一张噪声图能否按提示词变成红色横纹或蓝色竖纹？这一卷把 [ViT](../episode12_vision_transformers/README.md)、[VAE](../episode13_latent_models/README.md) 和[扩散采样](../episode14_diffusion_models/README.md)与一个可训练的文本编码器连接起来。

1. [Chapter 178 — 让图像块读取文本的交叉注意力](chapter178_cross_attention.md) 使用不同长度、不同宽度的查询与上下文，验证填充位置不会影响输出或梯度。
2. [Chapter 179 — 用 CLIP 对齐图像与文本](chapter179_clip.md) 训练图文双塔，分别取整句检索向量和逐词特征。
3. [Chapter 180 — TextDiT 如何让图块读取提示词](chapter180_text_dit.md) 将逐词交叉注意力放在图块自注意力与前馈网络之间，加入时间条件。
4. [Chapter 181 — 训练和运行中文提示词文生图](chapter181_text_to_image.md) 训练两阶段模型，固定噪声进行提示词对照，保存 PNG，并说明如何接入潜空间解码。

## 运行

在仓库根目录使用 [CPU 示例](../../../examples/text_to_image.jl)。默认从头训练，用到的图文对由脚本生成。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. examples/text_to_image.jl 红横纹 蓝横纹 红竖纹 蓝竖纹
```

可用 `--save` 保存推理所需的模型、参数和状态，随后用 `--load` 跳过训练。这里使用 Julia 原生序列化，只加载可信文件并保持 Julia 版本与项目环境一致。示例权重保存在本地的 `artifacts/` 目录。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. examples/text_to_image.jl --save artifacts/text_to_image/stripes.jls
OPENBLAS_NUM_THREADS=1 julia --project=. examples/text_to_image.jl --load artifacts/text_to_image/stripes.jls 蓝竖纹 红横纹
```

下图是默认四条提示词的实际采样结果。

![同一初始噪声下，模型按四个中文提示词生成红横纹、蓝横纹、红竖纹和蓝竖纹](stripes.png)

输出为 `artifacts/text_to_image/samples.png`，按输入顺序从左往右排列。示例只学习了这四种颜色与方向组合，适合检查文本是否影响采样。每张图的原始分辨率为 8×8，保存时用最近邻放大以便查看。组件的训练接口可接受其他图文对，真实图像和开放词汇生成需要另行训练与评估。
