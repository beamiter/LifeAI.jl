# Chapter 185 — 从真实图文对训练到独立推理

[Episode 16](README.md) · [训练器](../../../src/train/stable_diffusion.jl) · [命令行与示例](../../../examples/stable_diffusion.jl) · [离线测试](../../../test/episodes/episode16_stable_diffusion/chapter185_training/test_training.jl)

## 照片和对应的文字

[准备脚本](../../../examples/data/prepare_photo_captions.jl)从 scikit-image 的 v0.25.2 标签下载四张照片，逐个校验 SHA-256，再写入 UTF-8 JSONL。中文描述按照片内容编写。图片作者与许可依据见 [scikit-image 数据说明](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/_fetchers.py)。

| 图文清单顺序 | 原照片 | 训练描述 | 来源与许可 |
| --- | --- | --- | --- |
| 1 | [Chelsea](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/chelsea.png) | 绿眼睛的虎斑猫特写 | Stefan van der Walt，CC0 |
| 2 | [Coffee](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/coffee.png) | 木桌上的红色咖啡杯 | Rachel Michetti，Pikolo Espresso Bar，CC0 |
| 3 | [Rocket](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/rocket.jpg) | 蓝色夜空下的白色火箭 | SpaceX，公有领域 |
| 4 | [Astronaut](https://github.com/scikit-image/scikit-image/blob/v0.25.2/skimage/data/astronaut.png) | 穿橙色宇航服的宇航员 | NASA，Eileen Collins 照片，公有领域 |

## 使用自己的图片

把 JPEG 或 PNG 与描述写成[第 182 章](chapter182_image_caption.md)的 JSONL 格式。文件名相对清单目录解析。每行一条，保留每张照片对应的文字。下面是两条示意记录，实际训练需提供对应文件。

```jsonl
{"image":"images/coast.jpg","caption":"海边礁石上溅起的浪花"}
{"image":"images/forest.png","caption":"林间穿过薄雾的阳光"}
```

在项目根目录运行。训练命令只读取指定的本地图文对。生成命令只读取推理模型和提示词。

```bash
julia --project=. examples/stable_diffusion.jl train data/captions.jsonl artifacts/local.jls
julia --project=. examples/stable_diffusion.jl generate artifacts/local.jls artifacts/local.png \
  "海边礁石上溅起的浪花" "林间穿过薄雾的阳光"
```

命令行使用 32×32 RGB、批量大小 4，CLIP 至少需要两对图文，尽量使用不同的描述。示例在字符内部学习字节合并，词元序列上限为 64，包含起止标记。过长的描述默认报错。可以在 Julia 中调用 `StableDiffusionExample.train(manifest; truncate=true)` 明确允许截断。

## 三个训练阶段

| 阶段 | 输入和目标 | 默认设置 |
| --- | --- | --- |
| VAE | 重建 `[0,1]` RGB，Bernoulli 重建损失加权 KL | 140 次 Adam 更新，学习率 0.005，KL 权重 0.003 |
| CLIP | 成对图片和描述的双向对比损失 | 50 次更新，学习率 0.003，文本宽度 16 |
| TextUNet | 加噪的标准化潜变量、时间步与逐词条件，预测干净潜变量 | 240 次更新，学习率 0.003，10% 空提示词 |

这里的步数指命令行示例的参数更新次数。训练器按轮打乱索引，在步数达到设定值时结束。CLIP 阶段若只剩一个样本会跳过这个尾批，以保留负样本。其他阶段保留尾批。整套数据能放进一个批次时只解码一次，扩散阶段还会复用冻结的编码器输出。更大的数据集逐批读取，校准时按每批实际元素数合并总体统计量。校准只使用训练数据。

VAE 的两次步长 2 卷积将图像映射到 8×8×4。示例训练扩散模型时取后验均值并按通道标准化。若要抽取后验样本，可设置 `sample_posterior=true`。此时校准会计入后验方差。训练器还支持 `:epsilon` 和 `:velocity` 目标，推理时使用训练所得管线保存的同一目标和日程。

## 继续训练和生成

在运行过 `demo` 的仓库根目录启动 Julia。模型文件使用 Julia 原生序列化，只能加载可信文件。建议保持 Julia 版本和项目依赖一致。文件包含模型配置、分词器、潜变量统计量、参数与 Lux 状态。继续训练会创建新的优化器，无法恢复上次的动量和随机数进度。

```julia
using LifeAI, Random
include("examples/stable_diffusion.jl")
sd = StableDiffusionExample
fit = sd.load_model("artifacts/stable_diffusion/model.jls")
prompts = ["绿眼睛的虎斑猫特写", "木桌上的红色咖啡杯"]
images = sd.generate(fit, prompts; seed=187)
@assert size(images) == (32, 32, 3, 2)
sd.save_grid("artifacts/stable_diffusion/pair.png", images)
```

传入已有参数和状态后，训练器默认只更新 U-Net，沿用原潜变量统计量。如果更新了 VAE，默认重新校准。返回的 `pipe` 与 `ps`、`st` 应一起使用。

```julia
data = ImageCaptionDataset("artifacts/photos/captions.jsonl"; image_size=32)
updated = train_stable_diffusion(Xoshiro(188), fit.pipe, data;
    ps=fit.ps, st=fit.st, diffusion_steps=2)
@assert updated.ps.vae == fit.ps.vae && updated.ps.clip == fit.ps.clip
@assert updated.ps.denoiser != fit.ps.denoiser
```

`text_to_image` 直接接受字符串或批量提示词。示例的 `generate` 为每张图复制相同的初始噪声，以便隔离文本的作用。采样采用 16 步余弦日程中的 8 个 DDIM 时间步，引导强度为 1.25。也可指定 `sampler=:ddpm` 走完整反向链。负面提示词用于替换无分类器引导的空文本基线。最后还原潜变量通道尺度，VAE 解码后经 sigmoid 得到像素。

## 检查提示词是否影响输出

只检查 CLIP 的图文匹配，无法判断去噪器是否使用了文本。固定批内的初始噪声，按四条描述分别生成图片，再用像素均方误差找出每个结果最接近的训练图。下面的代码接着上一节运行。原照片只在生成完成后参与比较。

```julia
using Statistics: mean
for seed in (186, 187)
    samples = sd.generate(fit, data.captions; seed)
    reference = image_caption_batch(data).images
    errors = [mean(abs2, samples[:, :, :, i] .- reference[:, :, :, j])
              for i in 1:length(data), j in 1:length(data)]
    println(seed, " → ", argmin.(eachrow(errors)))
end
```

## CPU 实测结果

在 Julia 1.12.6、单线程 OpenBLAS 上，用种子 185 从头训练，三个阶段的平均训练损失如下。各行的损失定义和尺度不同，只在同一行内比较。

| 阶段 | 前 10 步 | 最后 10 步 |
| --- | ---: | ---: |
| VAE 重建与 KL | 2038.15 | 1642.36 |
| CLIP 双向对比 | 1.36160 | 0.000239 |
| U-Net 预测标准化潜变量的均方误差 | 0.77158 | 0.03680 |

CLIP 对四张照片检索文字时，排名第一的描述全部正确。以范围为 `[0,1]` 的 RGB 训练图为参照，VAE 重建的平均像素均方误差为 0.00703，种子 186 的文生图为 0.00877。使用种子 186 和 187 分别运行上面的检查，两次都得到 `[1, 2, 3, 4]`。在[对照图](comparison.png)中，留意第二行已经丢失的猫眼纹理和火箭边缘细节。训练去噪器时只看到了 VAE 编码的潜变量。

四张照片既用于训练也用于核对拟合效果。CLIP 配对结果只衡量对这四张图的检索，重建误差衡量 VAE 的信息损失，采样误差还受到去噪器和随机种子的影响。这些数值不能用于估计新场景或新提示词的生成质量。
