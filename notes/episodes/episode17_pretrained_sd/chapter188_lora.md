# Chapter 188 — 微调 SD 1.5 的 U-Net 注意力

[Episode 17](README.md) · [Julia 接口](../../../src/train/sd15_lora.jl) · [训练后端](../../../scripts/sd15/lora.py) · [离线测试](../../../scripts/sd15/test_lora.py)

## 只更新低秩矩阵

LoRA 保留原投影矩阵 `W`，在其输出上加一个低秩分支。对输入 `x`，实际计算为

```text
y = W x + scale × B (A x)
A ∈ ℝ^(rank × in_features)
B ∈ ℝ^(out_features × rank)
```

PEFT 把 `A` 初始化为高斯随机矩阵，把 `B` 初始化为零。因此在第一次更新之前，低秩分支对输出的贡献为零。这里令 `alpha = rank`，PEFT 内部的 `alpha / rank` 等于 1。推理时可用 `adapter_scale` 调节上式的 `scale`。

本章微调 SD 1.5 U-Net 自注意力和交叉注意力中的 `to_q`、`to_k`、`to_v` 和 `to_out.0`。共 128 个线性投影，每个投影新增 `rank × (in_features + out_features)` 个参数。选择 `rank=4` 时只更新 797,184 个参数。VAE、CLIP 和原有 U-Net 权重保持冻结。

## 从真实图文对开始

先按[第 186 章](chapter186_weights.md)准备本地模型，并按[第 187 章](chapter187_inference.md)配置运行环境。在仓库根目录运行下面的脚本，可以复用[第 185 章的四张照片](../episode16_stable_diffusion/chapter185_training.md)。

```bash
julia --project=. examples/data/prepare_photo_captions.jl
```

下方代码复用原清单中的中文描述。SD 1.5 主要用英文训练，[完整示例](../../../examples/sd15.jl)为同一组照片另配了英文描述。也可将下面的路径替换成自己的[图文清单](../episode16_stable_diffusion/chapter182_image_caption.md)。请使用有训练许可的图片，提供简短、明确的描述。训练使用原版 CLIP 分词器，超过 77 个词元（包括起止标记）的描述会报错。

```julia
using LifeAI

base = "artifacts/sd15/base"
adapter = "artifacts/sd15/chapter188.safetensors"
data = ImageCaptionDataset("artifacts/photos/captions.jsonl"; image_size=256)
fit = load_sd15(base; device=:auto, dtype=:auto, threads=4) do pipe
    train_sd15_lora(pipe, data, adapter;
        steps=4, seed=188, learning_rate=1e-4, rank=4, batch_size=1,
        gradient_checkpointing=true)
end
@assert length(fit.losses) == 4 && all(isfinite, fit.losses)
@assert fit.trainable_parameters == 797_184
@show fit.output fit.losses fit.seconds fit.peak_gpu_bytes
```

输出路径必须是尚未使用的 `.safetensors` 文件名。重复训练请换一个文件名。每次训练都创建新适配器和 AdamW 优化器。保存的文件只包含 U-Net 的 256 个 Float32 低秩矩阵，重载时仍需原始基座。文件不包含图像、优化器动量或训练进度。

## 每次更新发生了什么

1. Julia 分批读取图片，中心裁剪并缩放，将 Float32 像素写入临时文件。若步数不足一整轮，先按种子无放回地选择所需样本。后端通过内存映射读取，按轮洗牌，保留最后一个不完整批次。
2. 训练后端将像素从 `[0,1]` 映射到 `[-1,1]`。冻结的 VAE 产生后验均值与标准差，冻结的 CLIP 产生逐词上下文。主机最多缓存 128 条编码结果。重复使用同一图片时仍会重新采样潜变量、时间步和扩散噪声。
3. 后验样本乘以基座 VAE 的 `scaling_factor`。训练日程从基座配置构造，SD 1.5 使用噪声预测目标。U-Net 根据加噪潜变量、时间步和文本上下文预测噪声。训练器计算预测噪声与实际噪声的均方误差，反向传播后裁剪梯度范数，再更新低秩参数。
4. CUDA 可用时，半精度基座配合 Float32 低秩参数和损失计算。FP16 使用梯度缩放。开启 `gradient_checkpointing` 会在反向传播时重算部分激活，减少显存占用。CPU 用 Float32 运行。每一步都会检查损失与梯度是否有限，只有训练成功后才发布适配器。

## 用同一随机种子比较

以下代码启动新会话，先生成基准图，再加载适配器。两次采样保持提示词、初始噪声和 DDIM 参数相同。适配器只在指定它的那次调用中生效。

```julia
load_sd15(base; device=:auto, threads=4) do pipe
    prompt = "a close-up photo of a tabby cat with green eyes"
    opts = (; seed=189, steps=12, height=256, width=256)
    before = sd15_generate(pipe, prompt; opts...)
    after = sd15_generate(pipe, prompt; opts..., adapter=fit.output, adapter_scale=1.0)
    @assert size(before.images) == size(after.images) == (256, 256, 3, 1)
    @show before.nsfw after.nsfw
    @show maximum(abs, before.images .- after.images)
end
```

四次更新用于检查梯度、文件导出和独立重载。生成结果发生改变只能证明适配器参与了计算。评价微调效果还需保留独立的测试图文对，在多个随机种子和提示词下比较。

## 在 Julia 中检查单个投影

`load_sd15_tensor` 与 `load_sd15_lora` 可分别读取基座和适配器中的同一投影。下面验证低秩分支与公式等价，整个过程无需加载完整推理管线。

```julia
using Random
name = "mid_block.attentions.0.transformer_blocks.0.attn2.to_k"
W = load_sd15_tensor(base, :unet, name * ".weight")
factors = load_sd15_lora(fit.output, name)
x = randn(Xoshiro(188), Float32, size(W, 2), 3)
y = sd15_lora_projection(W, x, factors; scale=0.75f0)
@assert y ≈ Float32.(W) * x + 0.75f0 * factors.up * (factors.down * x)
```

离线测试在本地创建小型随机权重，验证参数冻结、适配器重放、重载后推理、异常恢复和尾批处理。CUDA 专项会在无显卡时跳过。

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 "$LIFEAI_SD15_PYTHON" scripts/sd15/test_lora.py -v
```
