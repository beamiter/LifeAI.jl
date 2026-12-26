# Episode 17 — 预训练 Stable Diffusion 1.5 与 LoRA

> 状态 Open

这一卷从原版 Stable Diffusion v1.5 权重生成图片，并在同一套模型上训练、保存和重载 U-Net LoRA。上一卷的 [Lux 小模型](../episode16_stable_diffusion/README.md)继续支持从随机参数开始训练。

1. [Chapter 186 — 下载与校验](chapter186_weights.md) 固定原 RunwayML 发布权重的公开镜像，解释镜像来源、许可和 Julia 原生 safetensors 读取。
2. [Chapter 187 — CPU 与 CUDA 推理](chapter187_inference.md) 配置依赖，控制设备、精度、DDIM、引导强度和负面提示词。
3. [Chapter 188 — U-Net LoRA 微调](chapter188_lora.md) 训练注意力投影的低秩矩阵，导出并核对适配器。
4. [Chapter 189 — 从权重到对照实验](chapter189_pipeline.md) 在相同起始噪声下比较基座和适配器，换进程验证重载。

![相同提示词与采样参数下的两张咖啡杯图片，左侧为 SD 1.5 基座，右侧为加载四步 LoRA 后的输出。](comparison.png)

左图使用预训练基座，右图加载了在四对真实图文上训练四步的 LoRA。两次都用 512×512 分辨率、相同的提示词和随机种子。可留意左下角白杯的杯柄和碟子。详细条件与结果见[第 189 章](chapter189_pipeline.md)。

## 先生成一张图

在仓库根目录运行。下载器会获取约 2.74 GB 的模型文件。下面使用 Linux、Python 3.12、Julia 1.12.6 和 CPU。[CUDA 安装与设备选择](chapter187_inference.md)中给出了对应的 PyTorch 版本。显卡环境请安装与驱动匹配的 PyTorch wheel。

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
julia --project=. examples/sd15.jl download artifacts/sd15/base
python3 -m venv artifacts/sd15/env
export LIFEAI_SD15_PYTHON="$PWD/artifacts/sd15/env/bin/python"
"$LIFEAI_SD15_PYTHON" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$LIFEAI_SD15_PYTHON" -m pip install -r scripts/sd15/requirements.txt
export LIFEAI_SD15_THREADS=4
julia --project=. examples/sd15.jl generate artifacts/sd15/base artifacts/sd15/first.png \
  "a photo of a red ceramic cup of cappuccino on a wooden table"
```

## 运行真实图文实验

```bash
julia --project=. examples/sd15.jl demo artifacts/sd15/base artifacts/sd15/run
```

示例会获取四张经校验的公开照片，生成基准图，训练适配器，随后用保存的权重再生成一次。输出目录需要是新路径。除上述下载步骤外，计算均在本机执行。可选环境变量 `LIFEAI_SD15_DEVICE` 指定 `auto`、`cpu`、`cuda` 或 `cuda:N`，`LIFEAI_SD15_DTYPE` 指定 `auto`、`float32`、`float16` 或 `bfloat16`。显式指定 CUDA 时设备不可用会报错。

Julia 负责固定权重版本、验证文件、读取图文批次和控制模型会话。预训练模型使用独立的本地 Python 进程执行 Diffusers、PyTorch 和 PEFT，保留 SD 1.5 的 CLIP、VAE 与安全检查器。会话内多次调用复用模型。使用完应关闭会话，推荐 `load_sd15(...) do pipe`。基础权重和 LoRA 使用 safetensors，不能直接读取旧版 `.ckpt`、SDXL 或上一卷的 Julia `.jls` 模型。
