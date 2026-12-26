# Chapter 201 — 提示词复用与静态缓存有效区

[Episode 10](README.md) · [提示词接口](../../../src/generation/hf_scoring_prompt.jl) · [打分实现](../../../src/generation/hf_continuations.jl) · [静态注意力](../../../src/generation/xla_kv_cache.jl)

[第 199 章](chapter199_qwen3_continuation_scoring.md)让一组候选共享预填充。实际使用时，第二组候选可能要等第一轮打分之后才能确定。例如先比较城市名，再比较不同标点的完整答复。只要发给模型的问题没有变化，就可以保留第一次预填充的结果。对图像和视频聊天，这样也省去了再次处理媒体和运行视觉塔的开销。

## 同一道题分两轮打分

下例沿用 Qwen3-0.6B 的分词器和权重。`bundle` 的加载方式见[真实权重基准](../../../benchmarks/qwen3_reusable_scoring.jl)。

```julia
using LifeAI

messages = [(role="user", content="法国的首都是哪座城市？只输出城市名。")]
prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
prepared = prepare_hf_scoring(bundle, prompt; max_candidate_tokens=2, cache=:static)

cities = ["北京", "东京", "巴黎"]
first_round = score_hf_continuations(prepared, cities)
@assert first_round.decode_steps == 0
@assert cities[first_round.best_index] == "巴黎"

answers = ["北京。", "巴黎。", "巴黎！", "巴黎。"]
second_round = score_hf_continuations(prepared, answers; ranking=:mean)
@assert second_round.decode_steps == 2
@assert score_hf_continuations(prepared, cities) == first_round
```

第一轮的三个城市名各占一个词元，直接查询提示词末位的全词表分布。第二轮只需要在“北京”和“巴黎”后各解码一次。标点是最后一个词元，读出分数后无需写入缓存。相同的候选可以重复出现，每项结果都有独立的数组。

`score_hf_continuations` 按输入顺序返回 `results`。每项包括 `token_ids`、`token_logprobs`、`logprob` 和 `mean_logprob`。默认 `ranking=:sum` 比较自然对数概率总和，`:mean` 比较每词元均值。`best_index` 在并列时取最先出现的一项。`decode_steps` 只统计当轮解码次数。各轮共用同一个提示词，每轮重新计算候选分支。

若改变问题中的选项顺序、聊天模板或媒体，必须重新准备提示词。用[第 200 章的一致性检查](chapter200_qwen3_scoring_efficiency.md)比较不同问法时，传给打分函数的候选内容、顺序和排序方式须保持一致，不能直接合并上面两轮的结果。

## 四个入口

以下入口都返回 `HFScoringPrompt`，并要求指定 `max_candidate_tokens`。它是**任意一个候选分词后的最大长度**，包含最后一个词元，取值为 1 至 1,000,000 的整数。每轮全部候选合计最多 1,000,000 个词元。超出预留长度的请求会在解码前报错。

| 模型或输入 | 准备函数 | 缓存与输入约束 |
|---|---|---|
| Qwen3、GPT-2 | `prepare_hf_scoring(bundle, prompt; …)` | 默认动态缓存，静态缓存按模型的 `max_seq_len` 分配 |
| [Qwen3 BF16](../../../src/generation/qwen3_deployment.jl) | `prepare_hf_qwen3_bf16_scoring(bundle_or_session, prompt; …)` | 独立的 K/V 与 RoPE 表，可设 `prefill_chunk_tokens`，默认 128 |
| [视觉聊天](../../../src/generation/qwen3_vl_scoring.jl) | `prepare_hf_qwen3_vl_scoring(vision, decoder, tokenizer, messages; …)` | 在准备阶段处理媒体、提取特征并预填充，支持动态和静态缓存 |
| 视觉词元和布局 | `prepare_hf_qwen3_vl_token_scoring(decoder, ids, layout; …)` | 含视觉占位符时传入 `vision_features`，视频需设 `allow_video=true`，候选必须用词元 ID |

- 提示词长 P，候选上限为 L，需要至少 P + L − 1 个上下文位置。BF16 与视觉静态缓存恰好按这个长度分配。BF16 复用源会话的权重和分词器，源会话当前的位置和已用缓存保持不变。视觉路径还检查 mRoPE 的位置范围。
- 提示词与候选分别编码。文本和 BF16 入口不会自动加聊天模板。字符串候选需自行保留开头的空格等字符。词元 ID 从 1 开始。MoE 专家卸载会话仍使用 `score_hf_qwen3_moe_offload!` 逐次打分。
- 准备时复制提示词 ID 和最后一列分数，在主机上计算一次全词表的归一化常数。对象持有模型参数引用、缓存和首词元分布，使用完应释放引用。保持模型、分词器、原生 BF16 权重包的生成配置及对象内部字段只读。更新这些数据后应重新准备。
- 同一对象用锁保护缓存遍历。要并行解码，请准备独立对象并为各自的缓存预留内存。静态缓存可以保留上一轮写过的槽位，每次从根位置开始，先覆盖下一槽位再使用。修改以前返回的数组不影响下一轮。

## 真实权重对照

Julia 1.12.6、Zen 4 CPU、单线程 OpenBLAS、`-O0`。Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`，Float32，静态缓存容量 256，提示词占 25 个词元。三组候选分别有 3、3、5 项，均为单词元。三组首选都是“巴黎”。两种方式的完整返回值逐项相等。

计时包括创建打分对象、提示词编码、缓存分配、预填充和候选打分。加载模型和生成聊天模板在计时前完成。每个进程先预热，再交替顺序测三轮，取各项中位数。每轮独立打分需要预填充三次，复用时只需一次。

| 测量 | 独立打分（秒） | 复用（秒） | 加速倍数 | 独立打分分配（字节） | 复用分配（字节） |
|---|---:|---:|---:|---:|---:|
| 初次测量 | 10.851 | 3.753 | 2.89 | 581,422,152 | 194,455,304 |
| 最终脚本新进程复测 | 5.630 | 1.887 | 2.98 | 581,420,880 | 194,455,464 |

两次测量的累计分配量都减少了 66.6%。累计分配量不反映峰值内存。共享主机同时运行其他测试，绝对耗时波动明显，不能用两次的时间差判断版本间的速度变化。

计时中设 `max_candidate_tokens=1`。随后将上限改为 2，重新准备对象，给带标点的四个双词元候选按均值排序。复用与独立打分结果相等，均只解码两步，重新查询第一组也得到原结果。

[第 199 章的 JSON 示例](../../../examples/qwen3_continuation_scoring.jl)另以无缓存的完整前向计算为参考。动态、静态两条路径都把三份答案各自打分所需的 12 步解码减为 6 步，逐词元对数概率的最大绝对误差均约为 `1.68e-5`，两者首选均为 `{"city":"巴黎"}`。

### BF16 与源会话隔离

[BF16 真实权重检查](../../../benchmarks/qwen3_bf16_reusable_scoring.jl)使用同一份 Qwen3-0.6B 检查点，源会话容量 64，预填充分块长度 32。私有缓存容量为 27 + 2 − 1 = 28，分块长度相应限制为 28。先用旧接口给五条候选打分，再向源会话追加“东京”，把位置推进到 28。随后从相同权重准备独立的 27 词元提示词，分四轮打分。每轮解码步数依次为 0、0、1、0，与旧接口的逐词元分数最大绝对误差为零。源会话位置保持在 28，所有层的 K/V 逐位保持原值。

这次问题中列出了选项，原文为“法国的首都是北京、东京还是巴黎？只输出城市名。”三个单词元城市名中，模型错误地首选“北京”。在“巴黎。”和“巴黎！”之间，首选是“巴黎。”。这组测试验证新旧接口给出相同分数，无法据此推断模型答题准确率。这里的措辞和数值精度都与上面的 Float32 例子不同。

## 为什么要隔离静态缓存的未使用部分

固定容量的缓存可能只写了很短的前缀。先给未使用的位置分配零注意力权重，再乘上整块 V，仍有可能算出 `0 × NaN` 或 `0 × Inf`。一次无效乘法就可能让这一行的输出变成 NaN。

通用文本模型的 `StaticGPTKVCache` 在普通解码时能从主机读取当前位置，只把有效的 K/V 送去做类型转换、维度重排和矩阵乘法。满容量的 Float32 输入可直接使用原数组。`XLAKVDecoder` 编译时位置是跟踪标量，因此保留固定形状，在矩阵乘法前把参与计算的无效 K/V 替换为零，同时在 softmax 前把无效位置的分数设为负无穷。这不会清空原缓存里的尾部数据。

[Qwen3 BF16 XLA](../../../src/models/bf16_xla.jl) 有独立的注意力实现，单步解码和分块预填充共用它。一个块里最后一个词元能看到截至本块末尾的所有有效位置。用这一行的可见范围排除左填充和未写入的尾部，先在重排后的 K/V 中把这两部分替换为零。计算 softmax 时仍分别使用每一行的因果掩码，避免前面的词元看见后面的词元。屏蔽只作用于计算用的临时数组。

[单步注意力基准](../../../benchmarks/static_kv_prefix.jl)用相同输入对照第 200 章的实现。Float32、头维度 64、8 个查询头、2 个 K/V 头、批量大小 1、物理容量 4,096。采用 Julia 默认优化等级，预热后交替测量 31 轮。每种长度均先核对截断后的独立参考结果。

| 有效长度 | 原实现分配（字节） | 本章分配（字节） | 减少比例 |
|---:|---:|---:|---:|
| 64 | 8,993,416 | 151,240 | 98.3% |
| 512 | 8,993,416 | 1,111,752 | 87.6% |
| 4,096 | 8,993,416 | 4,601,336 | 48.8% |

表中只统计一次注意力运算的累计分配中位数。K/V 预留容量没有改变。共享主机上的单步耗时波动较大，脚本会输出本机计时，不能将这些分配比例用于估计整模型生成速度。

## 验证范围

CPU 回归共通过 17,144 项。其中，文本、静态缓存、BF16 部署、MoE 和任务评估的 12 个文件通过 3,210 项，Episode 09 与 10 通过 13,934 项。另有 1 项 Qwen3-VL-2B 真实权重检查因未配置模型目录跳过。重复运行只计一次。另有 10,860 项共享前缀压力测试、17 项 BF16 真实权重检查和 51 项 XLA 编译检查通过。加上这些独立检查，共通过 28,072 项。

- [文本复用](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_reusable_scoring.jl)覆盖容量边界、重复项、修改输入和历史结果、解码抛错后的恢复、BF16 输出缓冲区覆盖，以及四线程下八个任务共用一个打分对象。GPT-2 另用字节级 BPE 检查空格和分词边界。
- [视觉复用](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter201_qwen3_reusable_scoring/test_qwen3_vl_reusable_scoring.jl)用微型解码器和测试视觉塔覆盖图像与视频混合输入、mRoPE 边界、动态和静态缓存、Float32 与 BF16。准备成功后即使清空原消息和帧列表，多轮打分仍能复现原结果，视觉塔调用计数保持为一次。
- [静态注意力](../../../test/episodes/episode01_transformer_and_training_foundations/chapter02_gpt_xla_kv_cache/test_static_prefix.jl)把无效槽位填成 NaN 和正负无穷，比较不同头数、批量和长度的输出与手工截断的参考实现。另以双样本 GQA 模型按位置解码至满容量，逐步对照无缓存结果。实际在 CPU 上编译运行 Reactant，4 步解码复用同一个编译结果，额外 16 项检查全部通过。
- [BF16 XLA 静态缓存](../../../test/episodes/episode05_deployment_memory_and_sampling/chapter20_qwen3_8b_xla_deployment/test_bf16_static_prefix.jl)通过 33 项普通 CPU 检查和 30 项额外的 Reactant CPU 编译检查。单步解码和三词元分块分别在三个不同的写入位置复用编译结果。每行对照单独截取有效位置的参考输出，同时验证左填充、无效尾部和原缓存内容。[分块预填充集成测试](../../../test/episodes/episode05_deployment_memory_and_sampling/chapter20_qwen3_8b_xla_deployment/test_qwen3_xla_deployment_xla.jl)在 CPU 编译后再通过 5 项检查。连续两个四词元块把位置推进至 4 和 8，第二块末位的首选词元与整段前向结果一致。这里没有测量 BF16 XLA 的吞吐量。
- [共享前缀压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter199_qwen3_continuation_scoring/stress_shared_prefixes.jl)通过 10,860 项，包括深度 100,000 的路径和 1,000 个不同的首词元。MoE 专家卸载会话原有的 328 项检查全部通过。

未运行全仓测试，也未验证实际 GPU 或大型 MoE 权重。Qwen3、GPT-2 的外部参考数据未配置。视觉测试保留 Julia 1.12 下来自图片依赖的 `PNGFiles.save` 兼容性警告。

## 复现

在仓库根目录执行。将 `MODEL_DIR` 设为本地 Qwen3-0.6B 目录。BF16 命令的 CPU 参数针对本次 x86 环境。单步基准会把指定的 Julia 源文件载入独立模块，只应使用可信版本。不提供文件时只测当前实现。

```bash
export OPENBLAS_NUM_THREADS=1
julia -O0 --project=. benchmarks/qwen3_reusable_scoring.jl "$MODEL_DIR"
julia -O0 --project=. -Cnative,-avx512bf16 benchmarks/qwen3_bf16_reusable_scoring.jl "$MODEL_DIR"
julia -O0 --project=. examples/qwen3_continuation_scoring.jl "$MODEL_DIR"

previous=$(mktemp)
git show 9f79f0e:src/generation/xla_kv_cache.jl > "$previous"
julia --project=. benchmarks/static_kv_prefix.jl "$previous"
rm -f "$previous"

julia -O0 --project=. test/runtests_qwen3_vl.jl
julia -O0 --project=. test/episodes/episode10*/chapter199*/stress_shared_prefixes.jl
LIFEAI_TEST_XLA=true julia -O0 --project=. test/episodes/episode01*/chapter02*/test_static_prefix.jl
LIFEAI_TEST_XLA=true julia -O0 -Cnative,-avx512bf16 --project=. test/episodes/episode05*/chapter20*/test_bf16_static_prefix.jl
julia -O0 -Cnative,-avx512bf16 --project=. -e '
    using Test, Random, Lux
    import LifeAI
    include(abspath(only(ARGS)))
' test/episodes/episode05*/chapter20*/test_qwen3_xla_deployment_xla.jl
julia -O0 -t4 --project=. -e '
    using Test, Random, Lux
    import LifeAI
    @testset "Chapter 201" begin
        for file in ARGS
            include(abspath(file))
        end
    end
' test/episodes/episode01*/chapter02*/test_kv_cache.jl \
    test/episodes/episode02*/chapter08*/test_qwen3_tokenizer_text_generation.jl \
    test/episodes/episode02*/chapter09*/test_qwen3_sampling_inference.jl \
    test/episodes/episode02*/chapter09*/test_hf_continuations.jl \
    test/episodes/episode02*/chapter09*/test_prefill_tail.jl \
    test/episodes/episode02*/chapter09*/test_reusable_scoring.jl \
    test/episodes/episode03*/chapter10*/test_gpt2_hf_parity.jl \
    test/episodes/episode05*/chapter19*/test_qwen3_cuda_deployment.jl \
    test/episodes/episode06*/chapter25*/qwen3_moe_offload_contract_test.jl \
    test/episodes/episode07*/chapter37*/test_qwen3_task_quality.jl
```
