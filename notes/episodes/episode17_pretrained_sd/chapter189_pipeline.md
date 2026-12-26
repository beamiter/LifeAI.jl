# Chapter 189 — 从预训练权重到可重载的 LoRA

[Episode 17](README.md) · [命令行示例](../../../examples/sd15.jl) · [端到端测试](../../../test/episodes/episode17_pretrained_sd/chapter189_pipeline/test_pipeline.jl)

## 运行对照实验

先按[安装步骤](README.md)配置 `LIFEAI_SD15_PYTHON`，并按[第 186 章](chapter186_weights.md)下载原版 SD 1.5 的固定镜像。在仓库根目录运行下面的命令，选用新的输出目录。

```bash
export LIFEAI_SD15_THREADS=4
julia --project=. examples/sd15.jl inspect artifacts/sd15/base
julia --project=. examples/sd15.jl demo artifacts/sd15/base artifacts/sd15/run
```

示例复用[第 185 章](../episode16_stable_diffusion/chapter185_training.md)的四张公开照片和校验值，在实验目录内写入图片和配套的英文 `training.jsonl`。这四张照片分别是虎斑猫、咖啡、火箭和宇航员。训练时中心裁剪为 256×256，批量大小为 1。每对图文参与一次更新，共四步。LoRA 秩为 4，学习率为 0.0001，训练种子为 188。

生成时固定种子 186，使用 20 步 DDIM 和 7.5 的引导强度，输出分辨率为 512×512。两次使用相同的英文提示词。

> a photograph of a red ceramic cup of cappuccino on a wooden table, soft morning light, shallow depth of field

| 文件 | 用途 |
| --- | --- |
| `base.png` | 原版 SD 1.5 直接生成 |
| `photo.safetensors` | 仅保存 U-Net 注意力的低秩权重 |
| `adapted.png` | 在同一基座上重载适配器后生成 |
| `comparison.png` | 从左至右并列显示前后两张图 |
| `metrics.json` | 记录版本、设备、提示词、逐步损失、耗时与平均像素绝对差 |

## 实测与解读

这次在 Julia 1.12.6、PyTorch 2.8.0 CPU 版和 4 个计算线程下运行。原始 FP16 权重以 Float32 执行。两次生成均通过模型自带的安全检查。[查看 1024×512 原始对照图](comparison.png)。

| 阶段 | 工作进程耗时 | 结果 |
| --- | ---: | --- |
| 基座生成 | 289.65 秒 | 512×512 RGB |
| LoRA 微调 | 31.81 秒 | 4 对图文，797,184 个可训练参数，256 个 Float32 矩阵 |
| 重载 LoRA 后生成 | 319.46 秒 | 512×512 RGB |

这些时间来自一次运行，包含工作进程中的采样或训练操作，不含快照校验、进程启动和 Julia 读写 PNG。运行期间还在并行测试，不能据此估计 LoRA 的额外耗时或 GPU 的加速比。

四次更新的噪声预测损失为 0.01019、0.15927、0.08761 和 0.00425。每步的图片、时间步和噪声都不同，直接比较首末两项无法判断是否收敛。将两张 PNG 转为 `[0,1]` 的 RGB 值，同位置像素的平均绝对差约为 0.02477。两张图都生成了多只杯子，前景白色杯子的把手和碟子轮廓有变化。四步训练验证了可训练性与重载效果，拟合质量和泛化仍需单独评估。

## 核对 Julia 和 NumPy 的投影

选择 U-Net 瓶颈处交叉注意力的键投影 `mid_block.attentions.0.transformer_blocks.0.attn2.to_k`，读取 1280×768 的基座矩阵和本次训练的两块权重。使用三个固定输入向量，对比 Julia 的分步计算与 NumPy 的合并矩阵计算。这个检查能发现展平顺序、矩阵转置和缩放错误。

```julia
using LifeAI
name = "mid_block.attentions.0.transformer_blocks.0.attn2.to_k"
W = load_sd15_tensor("artifacts/sd15/base", :unet, name * ".weight")
factors = load_sd15_lora("artifacts/sd15/run/photo.safetensors", name)
x = reshape(Float32.(0:768*3-1), 768, 3)
x = ((x .% 251) .- 125) ./ 125
y = sd15_lora_projection(W, x, factors; scale=0.75f0)
merged = Float32.(W) + 0.75f0 * factors.up * factors.down
@assert y ≈ merged * x
@show maximum(abs, y .- Float32.(W) * x)
```

实测 Julia 分步计算与 NumPy 使用 Float32 合并矩阵后计算 `(W + 0.75 × B × A) × x` 的最大绝对误差为 `1.67e-6`。相对于只用基座投影，最大输出变化为 `0.00227`。这个数值只针对本次适配器和指定输入。

## 用自己的照片微调

按[第 182 章](../episode16_stable_diffusion/chapter182_image_caption.md)准备本地 JSONL 清单，图片路径相对清单所在目录。仅使用有训练权限的内容。以下示例的文件名均为占位，请提供相应图片。

```jsonl
{"image":"photos/mug.jpg","caption":"a green ceramic mug on a kitchen counter"}
{"image":"photos/plate.png","caption":"a green ceramic plate on a wooden shelf"}
```

命令行 `train` 使用 512×512 输入、100 步 AdamW、秩 4、批量大小 1，输出文件必须是新路径。缩短实验或调整批次等参数时，可直接使用[第 188 章 Julia 接口](chapter188_lora.md)。原始模型目录中只允许存放权重快照。适配器与输出图片要保存在其他目录。

```bash
julia --project=. examples/sd15.jl train artifacts/sd15/base data/captions.jsonl artifacts/sd15/ceramic.safetensors
LIFEAI_SD15_ADAPTER="$PWD/artifacts/sd15/ceramic.safetensors" \
  julia --project=. examples/sd15.jl generate artifacts/sd15/base artifacts/sd15/ceramic.png \
  "a green ceramic mug by the window" "a green ceramic plate in morning light"
```

`generate` 只需要基座目录、可选适配器和提示词。每个提示词在横向拼图中占一列。省略 `LIFEAI_SD15_ADAPTER` 即可使用基座。该命令默认采用 25 步 DDIM。若要精确复现 `demo` 的 20 步采样，可以在新的 Julia 进程中运行下面的代码。

```julia
using LifeAI
include("examples/sd15.jl")
sd = SD15Example
load_sd15("artifacts/sd15/base"; threads=4) do pipe
    result = sd15_generate(pipe, sd.PROMPT; seed=186, steps=20,
        adapter="artifacts/sd15/run/photo.safetensors")
    sd.save_images("artifacts/sd15/reloaded.png", result.images)
end
```

## 验证范围

默认回归使用离线构造的小型输入。真实权重测试显式选择本地快照，读取对照图左侧已核验的基准图，缩放到 256×256 后训练一步。测试检查低秩投影是否变化、卸载适配器能否恢复原输出，以及新的进程能否复现适配后的输出。测试期间无需下载照片。

在最初的 128×128 三步采样测试中，安全检查器标记了部分结果并输出黑图，因此不能用这些结果比较 LoRA 的作用。当前测试使用独立的训练图，采样分辨率为 256×256，执行 6 步 DDIM，同时检查两张对照图的安全标记，避免把相同的黑图误判为成功复现。

```bash
LIFEAI_SD15_MODEL_DIR="$PWD/artifacts/sd15/base" LIFEAI_SD15_TEST_BACKEND=true \
  julia --project=. test/episodes/episode17_pretrained_sd/chapter189_pipeline/test_pipeline.jl
```

在有 NVIDIA 显卡的机器上安装相应的 CUDA 版 PyTorch，并在上述命令前设置 `LIFEAI_SD15_DEVICE=cuda`。该测试会检查显存分配记录。实际加速幅度应在同一批量、分辨率、采样步数和硬件上测量。
