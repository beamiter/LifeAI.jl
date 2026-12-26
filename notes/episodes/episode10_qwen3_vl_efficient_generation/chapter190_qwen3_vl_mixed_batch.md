# Chapter 190 — 同批混合贪心与采样，逐词元接收和停止

[Episode 10](README.md) · [批量生成](../../../src/generation/qwen3_vl_batch.jl) · [单条生成和聊天入口](../../../src/generation/qwen3_vl_generation.jl) · [CPU 示例](../../../examples/qwen3_vl_mixed_batch.jl)

## 一张图，两种回答

同一张图的两个问题可以共用已经准备好的视觉特征。第一个问题只问颜色，选概率最高的词元，收到一个词元后就停。第二个问题要求描述整张图，允许在多个候选词元之间采样。两条会话能否共用一次批量推理，并在第一条提前结束后重放第二条的答案？

以下代码假定已加载模型、分词器和两条会话。`chats` 的准备方式见[第 169 章](chapter169_qwen3_vl_prepared_media.md)。

```julia
using LifeAI, Random

seen = [Int[] for _ in chats]
function receive(column, token_id)
    push!(seen[column], token_id)
    return column == 1 ? :stop : nothing
end

sample = (; strategy=:sample, temperature=0.8, top_k=32, top_p=0.92)
draws = rand(MersenneTwister(190), Float64, 24, 2)
batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    cache=:static, max_new_tokens=[4, 24],
    sampling_by_request=[nothing, sample], sample_uniforms=draws,
    stop_token_ids_by_request=[Int[], nothing], on_token=receive)
@assert seen == [row.generated_ids for row in batch.results]
println.(getproperty.(batch.results, :completion))
```

### 选择策略

`generate_hf_qwen3_vl_batch` 和 `generate_hf_qwen3_vl_batch_tokens` 都接受 `sampling_by_request`。它与会话等长，包含预算为零的会话。默认沿用整批的 `strategy=:greedy`。如果整批设置为 `strategy=:sample, top_k=32, temperature=0.8`，下列几种写法的含义如下。

| 向量中的一项 | 此会话的行为 |
|---|---|
| `nothing` | 继承整批设置 |
| `(; top_k=8, top_p=0.9)` | 改用 8 个候选和 0.9 的累计概率阈值，温度仍为 0.8 |
| `(; strategy=:greedy)` | 改为贪心，去掉继承的采样参数 |
| `(; top_k=nothing)` | 将 top-k 恢复为完整词表，其他参数仍继承 |

从贪心切换到采样时，要在该项指定 `strategy=:sample`。未指定的温度、top-k、top-p 默认为 1、完整词表、1。每条结果都有自己的 `strategy`。只在采样列的 `trace` 中记录随机数和选中概率，开启 `capture_distribution=true` 后还会保留候选分布。

### 保持随机数位置

如果只在活跃会话中取随机数，第一条会话提前结束就会改变第二条会话下一步使用的随机数。这里沿用[第 160 章](chapter160_qwen3_vl_batch_sampling.md)的顺序。只要有一列设为采样，每个执行步都依次为所有列取值，贪心列、零预算列和已结束列的值被丢弃。整批结束后不再取值。

提供 `sample_uniforms` 可以完全绕过生成器的随机数消耗。形状为 `(最大生成预算, 会话数)`，所有元素都必须在 `[0, 1)` 内。矩阵按 `[步号, 列号]` 读取，保留调用方给出的 Float64 精度。整批均为贪心时不消耗随机数，也不接受重放矩阵或候选分布记录。

### 回调和缓存

- 单条聊天和词元入口调用 `on_token(token_id)`。批量入口每步按会话顺序调用 `on_token(column, token_id)`。列号和词元 ID 从 1 开始。零预算、填充和已结束的列不会收到回调。
- 返回 `:stop` 会保留刚选出的词元，并把该列的 `stop_reason` 设为 `:callback`。其他返回值不影响生成。命中停止词元时也会调用回调，此时 `:eos` 优先。末尾的词元尚未作为下一步输入写入 K/V。
- 回调同步执行。建议使用独立的生成 RNG，回调内不要复用当前缓存。一个词元可能只含部分 UTF-8 字节。要实时显示文字，聊天接口可直接使用[第 191 章的 `on_text`](chapter191_qwen3_text_stream.md)。
- 无效策略、回调参数个数和重放矩阵在视觉前向、取随机数和重置缓存前检查。执行中的回调抛错会中止整个调用并向上传播异常，静态缓存的逻辑长度归零。已经发送的词元和已经取用的随机数不会回滚。
- 提前结束的列保持在原位置，后续位置由 `cache_mask` 屏蔽。当前批次仍占用原来的缓存列数，运行中不能换入新会话。

## 复现

[离线测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter190_qwen3_vl_mixed_batch/test_qwen3_vl_mixed_batch.jl)使用小型 Float32 和 BF16 模型，比较单条、动态批量、新建静态缓存和复用缓存的生成结果。采样另用独立的筛选和逆累积分布计算检查，图像与预备视频的聊天测试会统计视觉塔调用次数。

```bash
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. --compiled-modules=no \
  -O0 -Cnative,-avx512bf16 test/runtests_qwen3_vl.jl
```

[CPU 示例](../../../examples/qwen3_vl_mixed_batch.jl)需要[完整的本地 2B 权重](../../local_model_assets.md#chapter-4347-qwen3-vl-2b-instruct-资产)。加载前校验 13 个文件。两座模型塔均使用 Float32，单是权重就需要约 7.93 GiB 内存。示例先保存正常生成的记录，再复用同一静态缓存，第一条会话收到首个词元就结束。程序检查回调收到的 ID、首条的贪心前缀和第二条的完整采样记录。

```bash
OPENBLAS_NUM_THREADS=3 julia --startup-file=no --project=. --compiled-modules=no \
  -O0 -Cnative,-avx512bf16 --heap-size-hint=10G \
  examples/qwen3_vl_mixed_batch.jl "$LIFEAI_QWEN3_VL_2B_MODEL_DIR"
```

## 验证范围

在 Julia 1.12.6、x86-64 CPU 上，Episode 09 和 10 的离线断言分别通过 1,878 项和 9,045 项，其中本章新增 1,332 项。另指定本地目录单独运行真实检查点测试，12 项全部通过。上述命令沿用仓库在 x86-64 上针对 LLVM 18 的 BF16 兼容设置。其他架构运行时请省略 `-Cnative,-avx512bf16`。

真实 `Qwen/Qwen3-VL-2B-Instruct` 在 CPU 上读取一张 256×256 的合成图。深蓝色背景中央有一个黄色正方形。两条会话的提示词分别长 87 和 88 个词元。第二次生成复用了第一次的静态 K/V 存储，得到以下结果。

| 会话 | 策略 | 返回词元数 | 停止原因 | 解码结果 |
|---|---|---:|---|---|
| 询问方块颜色 | 贪心 | 1 | `:callback` | ` yellow` |
| 中文描述形状、颜色和位置 | 采样 | 16，含 EOS | `:eos` | 图中是一个黄色的正方形，位于深蓝色的背景中央。 |

首条会话收到的词元 ID 为 13754，与基线的首个词元相同。第二条的 16 步记录与基线逐项相等，包括所选词元、采样随机数和选中概率。示例没有保存完整词表的 logits。这个对照验证了同一输入和计算环境下的重放行为，无法据此推断跨设备一致性或视觉问答准确率。

[CUDA 核验脚本](../../../scripts/verify_qwen3_vl_batch_static_cuda.jl)增加了三列混合策略对照，检查提前停止的贪心前缀、自定义筛选后的采样和继承共享策略的采样。当前环境没有可用的 CUDA 设备，尚未验证这条路径。
