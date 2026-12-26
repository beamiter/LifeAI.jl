# Chapter 181 — 训练和运行中文提示词文生图

[Episode 15](README.md) · [分词与文本条件](../../../src/data/clip_tokenizer.jl) · [采样入口](../../../src/generation/text_to_image.jl) · [完整示例](../../../examples/text_to_image.jl) · [测试](../../../test/episodes/episode15_text_to_image/chapter181_text_to_image/test_text_to_image.jl)

## 一次训练，多次换提示词

在仓库根目录启动 `julia --project=.`。下面训练一个合成条纹模型，生成四张 RGB 图，再更换提示顺序。第二次生成复用同一套权重。

```julia
include("examples/text_to_image.jl")
using .TextToImageExample
fit = TextToImageExample.train()
images = TextToImageExample.generate(fit)
@assert size(images) == (8, 8, 3, 4)
TextToImageExample.save_grid(images, "artifacts/text_to_image/samples.png")
pair = TextToImageExample.generate(fit, ["蓝竖纹", "红横纹"])
@assert isapprox(pair, images[:, :, :, [4, 1]]; atol=1f-4)
```

图像张量的轴依次是高、宽、通道、批次，灰度或颜色值在 `[0, 1]`。上例的 `generate` 为每个描述复制同一份初始噪声。换序时像素应随对应的文字一起移动，比较时为不同批量大小的浮点舍入保留容差。

## 从字符串到条件张量

训练脚本用 `fit_byte_bpe` 在五个单独的汉字上学习字节合并。每个字都能成为一个词元，颜色和方向各占一个位置。未见过的字符仍可拆成字节，能编码不等于模型学过它的含义。

```julia
using LifeAI, Lux
tok, clip = fit.pipe.tokenizer, fit.pipe.clip
prompts = ["红横纹", ""]
text = clip_tokenize(tok, prompts; max_length=clip.max_length)
@assert vec(sum(text.mask; dims=1)) == [5, 2]
condition, _ = clip_text_condition(clip, tok, prompts, fit.ps.clip, Lux.testmode(fit.st.clip))
@assert size(condition.tokens) == (clip.d_model, 5, 2)
```

`clip_tokenize` 支持 `ByteTokenizer` 和 `ByteBPETokenizer`，要求词表有 BOS、EOS、PAD。每列以 BOS 开始，以 EOS 结束，右侧填充到批内最大长度。掩码中 `true` 表示有效。空字符串也有起止标记。输入超长时默认报错，显式设置 `truncate=true` 会保留 EOS，按词元截断正文，可能切开多字节字符。推理时应复用训练时的分词器，词表大小相同并不能保证编号语义相同。

## 训练过程

1. 每个批次有四对图文，分别为红横纹、蓝横纹、红竖纹、蓝竖纹。每张图加入独立的小幅像素噪声。CLIP 用成对样本的双向交叉熵训练 40 步。图像塔采用 ViT，文本塔使用因果注意力，取最后一个有效词元作检索池化。
2. 固定训练好的 CLIP，把四个提示词和空字符串编码一次。TextDiT 使用逐词特征与掩码。每个样本以 12% 的概率换成空条件。若要联合微调，可以把 `clip_text_condition` 放入求导函数，集成测试验证了扩散损失对文本嵌入和交叉注意力的梯度。
3. 将像素从 `[0, 1]` 映射到 `[-1, 1]`，用 12 步余弦日程、逐图独立的时步和噪声加噪。训练 TextDiT 共 120 步，目标为干净图片 `prediction_type=:sample`。留出误差使用固定的加噪输入。留出图与训练图的颜色和方向组合相同，随机扰动不同。
4. 推理时每个图块读取整段提示词，使用 `12:-2:2` 六步确定性 DDIM。每步用引导强度 1.4 组合有条件与空条件预测，限制干净图片估计到训练区间，最后还原到 `[0, 1]`。

## 在固定噪声下核对结果

以下为 Julia 1.12.6、CPU Float32、单线程 OpenBLAS 上的结果。CLIP 训练使用种子 181，扩散训练使用 182。采样使用种子 183，四张输出只改变文本条件。

![四种提示词的实际生成结果，按红横纹、蓝横纹、红竖纹、蓝竖纹的顺序排列](stripes.png)

| 留出批次上的指标 | 训练前 | 训练后 |
| --- | ---: | ---: |
| CLIP 双向对比损失 | 2.63569 | 0.000344 |
| TextDiT 干净图预测的均方误差（训练区间） | 0.70924 | 0.00762 |

留出批次的四张图片都检索到了配对文本。另用种子 183 和 184 分别采样，将每张输出与一批新的参考图做像素均方误差比较。两次各有 4/4 张图片最接近对应描述的参考图。该对照验证了已训练的四个提示词与颜色、方向的对应关系，未测试新概念组合或自然图像。

## 控制采样和负面提示词

```julia
using Random
rng = Xoshiro(184)
noise = randn(rng, Float32, 8, 8, 3, 1)
guided = text_to_image(rng, fit.pipe, "红横纹", fit.ps, fit.st;
    sampler=:ddim, timesteps=[12, 9, 6, 3], initial_noise=noise,
    guidance_scale=1.2f0, negative_prompts="蓝竖纹")
full = text_to_image(rng, fit.pipe, "红横纹", fit.ps, fit.st; sampler=:ddpm)
@assert size(guided) == size(full) == (8, 8, 3, 1)
```

`text_to_image` 在反向循环前编码提示词。引导公式是 `基线 + 强度 × (正向预测 − 基线)`。强度 0 只使用基线，1 只使用正向预测，其他非负值组合两次预测。默认基线是空文本，也可提供共享的负面提示词或与批次等长的负面提示词向量。负面提示词用于调整预测方向，不能保证从输出中排除某个概念。

固定模型和计算环境，DDIM 可以用相同初始噪声与相同时步重放。DDPM 使用完整日程并在中间步骤再抽取噪声，重放还需相同的随机数状态。参数与状态分开传入，推理内部使用 `Lux.testmode`。

## 接入 VAE 潜空间

若去噪器训练在[第 177 章](../episode14_diffusion_models/chapter177_diffusion_pipeline.md)的标准化后验均值上，使用训练时的空间 VAE、均值和标准差构造 `TextToImagePipeline(tok, clip, model, schedule; vae, latent_mean, latent_std, prediction_type=:velocity)`。模型的高、宽、通道需匹配 VAE 的潜变量形状。参数和状态均需包含 `clip`、`denoiser`、`vae` 三个字段。

潜变量采样关闭像素裁剪。采样结束后先计算 `z = sample .* latent_std .+ latent_mean`，再送入解码器，对 Bernoulli 重建的 logits 取 sigmoid。集成测试逐元素对照手动解码，验证标量和逐通道标准化。上面的彩色示例直接训练像素去噪器，未训练潜空间文生图权重。
