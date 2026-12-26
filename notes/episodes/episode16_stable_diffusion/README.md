# Episode 16 — Stable Diffusion 与真实图文训练

> 状态 Open

本卷用 Julia 和 Lux 实现 Stable Diffusion 的基本训练和生成流程。图像由空间 VAE 压缩，CLIP 为每个词元提供上下文，U-Net 在多个分辨率上通过交叉注意力读取这些上下文。反向采样完成后，VAE 将潜变量解码为 RGB 图像。

1. [Chapter 182 — 从图文清单读取真实照片](chapter182_image_caption.md) 读取 JSONL、JPEG 和 PNG，按批次保持图文配对。
2. [Chapter 183 — 在多层 U-Net 中读取提示词](chapter183_text_unet.md) 验证时间调制、空间注意力、跳跃连接和文本掩码。
3. [Chapter 184 — 在 VAE 潜空间训练文本条件扩散](chapter184_latent_diffusion.md) 缓存后验与文本特征，计算潜变量统计量并构造引导采样的训练批次。
4. [Chapter 185 — 从真实图文对训练到独立推理](chapter185_training.md) 分阶段优化三个模型，保存、重载并按中文描述生成图像。

## 训练后的效果

![四列分别为虎斑猫、咖啡杯、火箭和宇航员。三行依次为训练输入、VAE 重建和按中文提示词生成的图片。](comparison.png)

从上到下依次为裁剪缩放后的训练照片、VAE 重建、只用中文提示词和噪声生成的结果。最后一行的四张图使用同一份初始噪声。每张图的原始分辨率为 32×32，这里放大五倍显示。[第 185 章](chapter185_training.md)列出了照片来源、训练指标和复现步骤。

## 跑通四张照片的实验

在仓库根目录运行[示例](../../../examples/stable_diffusion.jl)。首次运行需要联网获取约 1.6 MB 的公开照片。再次运行时复用已校验的文件。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. examples/stable_diffusion.jl demo
```

在 `artifacts/stable_diffusion/` 查看 `comparison.png`（输入、VAE 重建、文本生成三行）、`samples.png`（只含生成结果）和 `model.jls`（推理模型）。下次启动可直接生成，不需要训练清单和原照片。

```bash
julia --project=. examples/stable_diffusion.jl generate \
  artifacts/stable_diffusion/model.jls artifacts/stable_diffusion/pair.png \
  "蓝色夜空下的白色火箭" "木桌上的红色咖啡杯"
```

这里的 `StableDiffusion` 采用 LifeAI 的分词器、CLIP、卷积 VAE 和文本条件 U-Net，从随机参数开始训练。示例仅用于验证四对图文的拟合和采样，原始输出为 32×32。它不加载官方 SD 1.x、SDXL 或 Diffusers 检查点。自然语言泛化、大规模训练和 GPU 性能仍需独立验证。
