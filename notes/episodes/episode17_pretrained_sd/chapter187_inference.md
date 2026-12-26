# Chapter 187 — 用预训练 SD 1.5 在 CPU 和 CUDA 上生成图像

[Episode 17](README.md) · [Julia 接口](../../../src/generation/sd15.jl) · [推理实现](../../../scripts/sd15/runtime.py) · [离线测试](../../../scripts/sd15/test_runtime.py)

## 加载一次，生成多次

先按[第 186 章](chapter186_weights.md)准备本地快照。推理和 LoRA 微调共用一套可选 Python 依赖。先为当前平台安装 PyTorch 2.8.0，再安装[固定版本的依赖](../../../scripts/sd15/requirements.txt)。下面的命令适用于 Linux、Python 3.12 和 CPU。CUDA 用户请根据驱动选择 [PyTorch 官方提供的 2.8.0 CUDA 安装命令](https://pytorch.org/get-started/previous-versions/#v280)，替换安装 CPU 版 PyTorch 的那一行。

```bash
python3 -m venv artifacts/sd15/env
export LIFEAI_SD15_PYTHON="$PWD/artifacts/sd15/env/bin/python"
"$LIFEAI_SD15_PYTHON" -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
"$LIFEAI_SD15_PYTHON" -m pip install -r scripts/sd15/requirements.txt
```

在同一终端从项目根目录运行 `julia --project=.`。Julia 先校验快照，再启动本地 [Python 工作进程](../../../scripts/sd15/worker.py)。该进程从指定目录读取配置和 safetensors 权重，固定使用 Diffusers 和 Transformers 提供的组件。加载后，重复请求会复用内存中的模型。离开 `do` 块时释放进程和显存。

```julia
using LifeAI: load_sd15, sd15_generate
using FileIO: save
using ImageIO
using ColorTypes: RGB

load_sd15("artifacts/sd15/base"; device=:auto, dtype=:auto, threads=4) do pipe
    @show pipe.info.device pipe.info.dtype pipe.info.gpu
    prompt = "a studio photograph of a red ceramic coffee cup on a wooden table"
    result = sd15_generate(pipe, prompt; seed=186, steps=25, height=512, width=512,
                           negative_prompts="blurry, text", guidance_scale=7.5)
    @assert size(result.images) == (512, 512, 3, 1)
    @show result.seconds result.peak_gpu_bytes result.nsfw
    if !only(result.nsfw)
        pixels = result.images
        save("artifacts/sd15/cup.png",
             RGB.(pixels[:, :, 1, 1], pixels[:, :, 2, 1], pixels[:, :, 3, 1]))
    end
end
```

返回的 `images` 为 `Float32`，按高、宽、RGB 通道、批次排列。工作进程在 VAE 解码后运行官方安全检查器，再传回 8 位 RGB 像素和每张图的 `nsfw` 标记。Julia 将像素除以 255，得到 `[0, 1]` 范围的数值。后端发生错误时会终止会话，修正原因后可重新加载。

## 一个提示词怎样变成图

1. SD 1.5 的 CLIP 分词器和文本塔产生逐词元条件，最大序列长度为 77，包含起止标记。优先使用简短英文描述，过长输入会被 Diffusers 截断。
2. 对于 512×512 的输出，U-Net 在 64×64×4 的潜空间预测噪声。高度和宽度都必须是 8 的正整数倍。可降低分辨率和步数来快速检查 CPU 流程，细节和构图会受到影响。
3. 采样沿用快照中的 1000 步噪声日程，采用 DDIM、`eta=0` 和 `trailing` 时间步间距，从第 999 个时间步开始。每次请求为每条提示词建立相同种子的 CPU 随机数发生器，便于在相同初始噪声下比较多条提示词或 LoRA 强度。不同设备和精度之间仍可能产生数值差异。
4. 当 `guidance_scale > 1` 时，无分类器引导使用空提示词或指定的负面提示词作为基准。传入多条正面提示词时，负面提示词可用一个共享字符串或等长的字符串向量。第 188 章训练得到的 U-Net LoRA 可用 `adapter` 和 `adapter_scale` 设置，仅在本次生成期间加载。

## 选择设备和验证加速路径

| 设备参数 | 默认精度 | 行为 |
| --- | --- | --- |
| `:auto` | GPU Float16，CPU Float32 | 根据当前 Python 环境中的 PyTorch 选择设备 |
| `:cpu` | Float32 | 可用 `threads` 限制 PyTorch CPU 线程数 |
| `:cuda` 或 `"cuda:1"` | Float16 | 使用当前 GPU 或指定的可见 GPU，不可用时报错 |

CUDA 可显式设置 `dtype=:float32`。支持原生 BF16 的显卡也可以使用 `dtype=:bfloat16`。后端将文本塔、U-Net、VAE 和安全检查器放在同一设备上。U-Net 和 VAE 使用 PyTorch 的缩放点积注意力，CUDA 卷积使用通道在末尾的内存布局。VAE 对批量图像逐张解码以降低峰值显存。

在同一分辨率、批量和步数下，先运行一次预热，再比较 `result.seconds`。计时包含工作进程输出像素和 CUDA 同步，加载耗时单独记录在 `pipe.info.seconds` 中。`result.peak_gpu_bytes` 是这次请求期间 PyTorch 在当前设备上的峰值已分配字节数，包含常驻模型参数。CPU 返回 0。

离线测试在临时目录创建一套小型随机权重，覆盖本地加载、提示词与噪声、LoRA 生效和卸载、错误恢复及安全检查。仅在可用 CUDA 设备上执行真实 GPU 推理测试。

```bash
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 "$LIFEAI_SD15_PYTHON" scripts/sd15/test_runtime.py -v
```
