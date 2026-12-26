# Chapter 169 — 复用图像与视频特征，按会话设置停止词元

[Episode 10](README.md) · CPU 验证通过 · [视觉特征](../../../src/generation/qwen3_vl_media.jl) · [批量生成](../../../src/generation/qwen3_vl_batch.jl) · [回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter169_qwen3_vl_prepared_media/test_qwen3_vl_prepared_media.jl)

## 一段视频，两次提问

假设已经载入视觉塔 `vision`、文本模型 `decoder`、分词器 `tokenizer` 和两份处理器配置。准备时传入一个原始聊天内容项，视频的路径、帧率和抽帧方式在这一步确定。

```julia
using LifeAI

specs = (; processor_spec, video_processor_spec)
clip = Qwen3VLPreparedMedia(vision,
    (type="video", video=video_path, target_fps=2.0, max_frames=16);
    specs...)

function ask_clip(clip, question)
    [(role="user", content=Any[
        (type="video", video=clip),
        (type="text", text=question),
    ])]
end

chats = [ask_clip(clip, "画面里有什么？"), ask_clip(clip, "物体向哪里移动？")]
answers = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    specs..., max_new_tokens=[8, 32], cache=:static,
    stop_token_ids_by_request=[nothing, Int[]])
println.(getproperty.(answers.results, :completion))

followup = generate_hf_qwen3_vl(vision, decoder, tokenizer,
    ask_clip(clip, "最后一帧发生了什么？"); specs..., max_new_tokens=24)
println(followup.completion)
```

图像使用 `Qwen3VLPreparedMedia(vision, (type="image", image=path); specs...)`，随后放在 `image` 字段。一次请求中可任意交错使用原始媒体与已准备的媒体。调用方应根据后续复用次数选择要准备的内容。只提问一次时，直接传入原始媒体可以让多项输入共享一次视觉前向。

### 保存了什么

- 准备对象持有视觉塔参数的引用，以及合并后的主特征和三份 DeepStack 特征。它还记录媒体类型、处理器配置、网格、原图和缩放尺寸、视频时间戳。它不保留输入帧、像素矩阵或合并前的 patch 隐状态。
- 生成时重建提示词、视觉占位符、mRoPE 位置和文本 K/V。单项同精度请求可以直接读取已准备的特征。多个媒体按聊天顺序拼接，只有具有生成预算的会话中的新增媒体需要运行视觉塔。Float32 视觉塔配 BF16 解码器仍需 `allow_fp32_vision=true`，拼接时直接写入 BF16 目标矩阵。
- 复用时必须沿用原视觉塔和相应处理器配置。重新指定视频抽帧或时间参数会报错。将特征和权重视为只读，若原地更新了权重，必须重新准备。释放模型前也要释放对准备对象的引用。此接口没有全局缓存或自动淘汰。
- 调整媒体组合会改变矩阵乘法的形状。小型 CPU 模型上的数值核对不能保证所有 GPU 上以不同批次运行都逐位相同。

## 分别控制每个会话何时结束

`generate_hf_qwen3_vl_batch` 和 `generate_hf_qwen3_vl_batch_tokens` 都接受 `stop_token_ids_by_request`。外层向量与会话一一对应，包含零预算项。优先沿用已有的 `stop_token_ids` 共享设置，按需覆盖某些列。

| 每列设置 | 作用 |
|---|---|
| `nothing` | 继承共享集合。未指定共享集合时，聊天接口使用分词器的 EOS，低层接口使用可用的 checkpoint EOS 和 BOS |
| `Int[]` | 禁用停止词元，按该会话的生成上限结束 |
| `[2, 3]` | 只在生成第 2 或第 3 号词元时停止。也可传元组或集合 |

词元 ID 从 1 开始。命中的词元保留在 `generated_ids` 中，停止原因是 `:eos`。采样仍按整批列顺序取随机数，一列提前结束不会移动其他列的随机数位置。无效设置在视觉前向、取随机数和重置可复用缓存之前被拒绝。

## 复现

回归测试先将 8 帧合成图像编码成 MP4，按相邻帧对采样，记录原始路径下的生成结果。删除临时文件后，用已准备的视频重新生成，核对提示词、时间戳、位置编码、输出词元和逐步生成记录。视觉塔调用次数在第二次生成时保持不变。

[CPU 基准](../../../benchmarks/qwen3_vl_prepared_media.jl)使用第 43 章的四层 Float32 小型视觉塔和固定种子生成的 16 帧 16×16 RGB 视频。分别测量准备一次、直接传入视频、传入准备对象，预热后取 7 次中位数。每次都核对主特征和三份 DeepStack 特征。范围仅含内存中的媒体处理与视觉前向，不含视频文件解码、分词和文本生成。

```bash
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. --compiled-modules=no \
  -O0 -Cnative,-avx512bf16 benchmarks/qwen3_vl_prepared_media.jl
julia --project=. test/runtests_qwen3_vl.jl
```

Julia 1.12.6、Zen 4 CPU、单线程 BLAS 上的结果如下。使用与本轮 CPU 回归相同的 `-O0` 设置，机器和优化级别都会影响绝对数值。

| 操作 | 耗时中位数（毫秒） | 累计分配中位数（字节） |
|---|---:|---:|
| 准备一次 | 30.184 | 11,661,552 |
| 每次传入原始帧 | 32.057 | 11,659,584 |
| 每次传入已准备的视频 | 0.021 | 23,552 |

这里的 128 个视觉词元对应四个 6×128 的 Float32 矩阵，共保留 12,288 字节的特征。表中的累计分配包括临时对象。若要估算实际模型的特征存储量，可用四倍的视觉词元数乘以输出宽度和每个元素的字节数。这项测量无法推算完整模型的端到端加速比。

[双会话示例](../../../examples/qwen3_vl_batch.jl)可以在装有 CUDA 和对应权重的环境中运行。`--prepare` 让贪心生成、采样和固定随机数重放共用首帧和视频的视觉特征。省略该参数会按原流程执行。

```bash
julia --project=. examples/qwen3_vl_batch.jl "$MODEL_DIR" "$VIDEO" 8,32 adjacent_pairs --prepare
```

[CUDA 核验脚本](../../../scripts/verify_qwen3_vl_batch_static_cuda.jl)增加单视频原始与预备路径的 K/V 和 logits 对照，以及混合媒体、逐会话停止和非法输入后缓存不变的检查。本章尚未运行真实权重和 GPU 验证。
