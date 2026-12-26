# Chapter 186 — 获取并核验 Stable Diffusion v1.5 预训练权重

[Episode 17](README.md) · [Julia 加载器](../../../src/io/hf_sd15.jl) · [固定文件清单](../../../src/io/sd15_manifest.json) · [测试](../../../test/episodes/episode17_pretrained_sd/chapter186_weights/test_weights.jl)

[第 185 章](../episode16_stable_diffusion/chapter185_training.md)在四张照片上从头训练了一个小型模型。本章加载已发布的 Stable Diffusion v1.5 检查点。两者的分词器、网络结构与参数名各自独立，上一章的 `model.jls` 不能替换这里的权重。

原 RunwayML 仓库已停用。这里使用 [Hugging Face 上的 v1.5 镜像](https://huggingface.co/stable-diffusion-v1-5/stable-diffusion-v1-5/blob/451f4fe16113bff5a5d2269ed5ad43b0592e9a14/README.md)，镜像维护者与 RunwayML 无隶属关系。模型卡标注的许可为 CreativeML Open RAIL-M。使用或分发权重前请阅读许可和模型卡中的限制。

## 下载固定快照

在仓库根目录运行下面的命令。下载、校验和单张量读取全部由 Julia 完成，无需安装 Python 推理环境。

```bash
julia --project=. examples/sd15.jl download artifacts/sd15/base
```

下载器固定到提交 `451f4fe16113bff5a5d2269ed5ad43b0592e9a14`。15 个文件合计 2,742,217,630 字节，包含四个 FP16 safetensors 文件、分词器、调度器及模型配置。目录应专用于此快照。模型、训练数据、LoRA 适配器和生成图应分目录存放。

也可以直接调用 `download_sd15_weights("artifacts/sd15/base"; chunk_bytes=8 * 1024^2)` 调小 HTTP 分片。默认每片 32 MiB，临时网络错误会重试当前分片。每个文件先写入临时目录，经大小与 SHA-256 校验后再移到目标位置。重新执行会校验并复用已有完整文件，未完成的文件从头下载。遇到不匹配的文件时保留原文件并报错。先检查文件来源，必要时另选空目录。目录中不得混入额外的模型文件、分词器配置或符号链接。

## 离线检查

```julia
using LifeAI

dir = "artifacts/sd15/base"
snapshot = inspect_sd15_weights(dir)
@assert snapshot.verified
@assert snapshot.bytes == 2_742_217_630
@assert snapshot.components.unet.tensors == 686
@assert sum(c -> c.tensors, snapshot.components) == 1528
```

默认完整校验会顺序读取全部文件。safetensors 文件开头用八个小端字节记录 JSON 索引长度，随后是各张量的名称、类型、形状和数据偏移。检查器验证索引摘要、元素字节数、数据边界及偏移连续性，无需把全部权重放入内存。对已完整核验且未改动的可信目录，可用 `verify=false` 跳过四个大文件的数据区哈希。此时仍验证文件大小、所有小文件及权重索引的 SHA-256，返回的 `verified` 为 `false`。

| 组件 | FP16 张量 | Int64 张量 | 用途 |
| --- | ---: | ---: | --- |
| `text_encoder` | 196 | 1 | CLIP 文本条件，序列长度 77、特征宽度 768 |
| `unet` | 686 | 0 | 预测 4 通道潜空间中的噪声 |
| `vae` | 248 | 0 | 在 RGB 图像和 4 通道潜变量之间转换 |
| `safety_checker` | 396 | 1 | 评估生成图片，配套图像预处理器一起加载 |

## 在 Julia 中按名称读取权重

```julia
w = load_sd15_tensor(dir, :unet, "conv_in.weight"; verify=false)
@assert eltype(w) == Float16
@assert size(w) == (320, 4, 3, 3)

ids = load_sd15_tensor(dir, :text_encoder, "text_model.embeddings.position_ids";
                       verify=false)
@assert ids == reshape(Int64.(0:76), 1, :)
```

单张量读取默认校验所选组件的完整文件。上面已在同一目录完成校验，所以只复查索引后定位并读取所需的数据。数组保持 PyTorch 的逻辑轴顺序。卷积核四个轴分别为输出通道、输入通道、高度和宽度。若准备交给 Julia 的卷积算子，还要按对应算子的布局和卷积约定转换。

可设置环境变量 `LIFEAI_SD15_MODEL_DIR` 让本章测试额外核对真实快照与部分权重值。默认测试使用本地小型样本，不会联网。继续阅读[第 187 章](chapter187_inference.md)了解预训练推理。
