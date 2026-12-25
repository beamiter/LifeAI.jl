# Chapter 168 — 视频逐帧预处理与按会话限制生成长度

[Episode 10](README.md) · CPU 验证通过 · [预处理基准](../../../benchmarks/qwen3_vl_video_cpu.jl) · [回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter168_qwen3_vl_video_preprocessing/test_qwen3_vl_video_preprocessing.jl)

## 从抽帧到视觉输入

第 157 章让解码器只保留采样帧。进入处理器后，原实现还会保存全部 RGB 副本、归一化的 Float32 帧，并通过元素类型为 `Any` 的帧表逐像素打包。现在每段视频只构建一次双三次插值系数表，各帧共用水平和垂直缩放缓冲。已对齐的 RGB 数组可以直接读，四维张量按时间轴取视图。归一化的结果按视觉塔的顺序直接写入输出矩阵。最后一个时间组缺帧时，重复写入最后一帧的值。

归一化仍然先将均值和标准差乘以 255，再在 Float32 中做减法和除法。外部已经归一化的 CHW 输入仍可通过 `qwen3_vl_patchify_video` 打包。测试另用张量轴置换构造参考，覆盖不同通道的均值和标准差、两种时间块大小、奇数帧、非正方形帧和需要缩放的输入。

抽帧仍默认均匀分布，相邻帧配对仍需显式启用。两种策略现在共用整数插值，恰好落在半帧时向上取整。原先从 35 帧均匀抽取 29 帧（`frame_factor=1`）时，第 22 个位置的 25.5 会因浮点误差选到索引 25。现在选到索引 26，且 `total_frames=typemax(Int)` 时末帧也能精确表示。

### CPU 累计分配

Julia 1.12.6，Zen 4，默认优化级别。分别加载 `14925e2` 和本轮处理器源码，对相同的合成 RGB 帧预热一次，取后续 7 次调用的中位数。三个输入的 Float32 输出字节 SHA-256 均与基线相同。

| 帧数 × 高 × 宽 | 输出高 × 宽 | 原分配 (B) | 本轮分配 (B) | 输出矩阵 (B) |
| --- | --- | ---: | ---: | ---: |
| 32 × 96 × 128 | 96 × 128 | 30,684,552 | 4,720,400 | 4,718,592 |
| 128 × 96 × 128 | 96 × 128 | 122,733,896 | 18,879,760 | 18,874,368 |
| 32 × 89 × 132 | 96 × 128 | 33,121,928 | 4,835,184 | 4,718,592 |

上述测量从已采样的内存帧开始，包含最终矩阵的分配，不包含视频解码、视觉塔或设备传输。分配量无法直接换算成进程峰值或显存节省。可在当前仓库运行同一份脚本，将第二行的路径换成基线工作树。

```bash
julia --startup-file=no --project=. benchmarks/qwen3_vl_video_cpu.jl
julia --startup-file=no --project=/path/to/14925e2 benchmarks/qwen3_vl_video_cpu.jl
```

## 每条会话独立设置生成上限

`generate_hf_qwen3_vl_batch` 和 `generate_hf_qwen3_vl_batch_tokens` 仍可接受单个非负整数。也可以按输入顺序提供一个整数向量。例如，[双会话示例](../../../examples/qwen3_vl_batch.jl)里的首帧和视频可以分别限制为 8 和 32 个 token。

```bash
julia --project=. examples/qwen3_vl_batch.jl "$MODEL_DIR" "$VIDEO" 8,32 adjacent_pairs
```

在 Julia 中，传入对应的长度向量即可。

```julia
limits = [8, 32]
out = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    max_new_tokens=limits, cache=:static)
@assert all(length(r.generated_ids) <= n for (r, n) in zip(out.results, limits))
```

- 达到长度上限的列停止追加有效 K/V。预算为零的会话仍处理输入并返回提示信息，跳过视觉塔，`cache_mask` 中没有有效位置。同批其他列继续运行，不能用零预算绕过提示长度检查。
- 整批共用左侧补齐后的物理宽度。设最长提示长度为 `W`，最大生成上限为 `N`，静态缓存每列至少需要 `W + max(0, N - 1)` 个位置。两项最大值可能来自不同会话。容量不足会在视觉塔计算和复用缓存重置之前报错。
- 采样回放使用 `N × 会话数` 的 `sample_uniforms` 矩阵。列号始终对应原会话，提前停止不会让其他列错用随机数。

本轮用 CPU 小模型和测试视觉塔检查批量生成，未重跑真实权重或 CUDA 性能实验。[CUDA 验证脚本](../../../scripts/verify_qwen3_vl_batch_static_cuda.jl)沿用[第 159 章](chapter159_qwen3_vl_batch_static.md)的命令，新增三条会话分别生成 1、3、8 枚 token 的贪心对照以及中间会话设为零预算的采样对照。第 167 章实拍检测框的后处理对照另见[离线重放](../../qwen3_vl_real_video_replay.md)。


## 本轮验证范围

Julia 1.12.6 在 CPU 上加载完整 LifeAI 模块，使用 `--compiled-modules=no -O0 -Cnative,-avx512bf16` 和单线程 OpenBLAS，依次执行语义记忆排名测试与默认测试入口中 Episode 09、10 的测试组。共通过 9,532 项。

| 测试组 | 通过 | 跳过 |
| --- | ---: | ---: |
| 语义记忆排名 | 659 | 0 |
| Episode 09 | 1,878 | 1 |
| Episode 10 | 6,995 | 0 |

第 158–160 章的 2,524 项批量测试和本章的 114 项视频预处理测试均已计入 Episode 10。未设置 `LIFEAI_QWEN3_VL_2B_MODEL_DIR`，因此跳过真实模型检查。图像读写测试触发了一次 Julia 1.12 关于 `PNGFiles.save` 定义可见性的警告，测试通过。另在独立 Python 环境中运行离线评分和上下文测试，40 项全部通过。本轮未执行全仓 `Pkg.test()`。
