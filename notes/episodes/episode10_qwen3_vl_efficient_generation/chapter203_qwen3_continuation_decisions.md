# Chapter 203 — 候选分差决策与按需静态缓存

[Episode 10](README.md) · [决策接口](../../../src/generation/continuation_decisions.jl) · [候选筛选](../../../src/generation/hf_top_continuations.jl) · [静态缓存](../../../src/generation/xla_kv_cache.jl)

如果输入两次“巴黎。”，它可能同时占据[前 K 名](chapter202_qwen3_top_continuations.md)中的第一和第二位。直接相减会得到零，掩盖它相对其他城市的领先幅度。`decide_hf_continuation` 先按词元序列去重，再找出分数最高的两个不同答案。这样既保留了原始下标，也能用精确剪枝省去部分解码。

## 一条提示词

用 Qwen3-0.6B 的模型包 `bundle` 运行以下示例。这里每个城市名连同句号正好占两个词元。

```julia
using LifeAI

messages = [(role="user", content="法国的首都是哪座城市？只输出城市名并加句号。")]
text = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
labels = ["北京。", "东京。", "伦敦。", "纽约。", "柏林。", "罗马。", "上海。", "巴黎。", "巴黎。"]
decision = decide_hf_continuation(bundle, text, labels; cache=:static, min_margin=0.5)
answer = isnothing(decision.best_index) ? nothing : labels[decision.best_index]
@show answer decision.reason decision.margin labels[decision.indices]

prompt = prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=2)
@assert decide_hf_continuation(prompt, labels; min_margin=0.5) == decision
```

- 可以给 Qwen3 或 GPT-2 文本模型包直接传提示词和候选。复用提示词时，也可以传入由 BF16、Qwen3-VL 或 MoE 卸载接口准备的 `HFScoringPrompt`。各类对象支持的输入见[上一章](chapter202_qwen3_top_continuations.md)。
- 候选单独编码，不会自动补空格或 EOS。词元 ID 相同的输入只保留最早的下标，至少需要两条不同序列。含义相近而词元不同的答案仍分别计分。
- `indices` 给出两条原始下标，`results` 保留对应的词元、逐词元分数、总分与均值。`prompt_ids`、`ranking` 和 `decode_steps` 分别记录提示词、排序方式与实际解码次数。
- `margin` 是第一名减第二名的分数。默认 `ranking=:sum` 用自然对数概率总和，`:mean` 用每个词元的平均值。两个入选分数必须有限。`min_margin` 要求为有限非负实数，默认 0。上例的 0.5 只用于演示，实际阈值应在具体任务上校准。

## 多条提示词

```julia
orders = ("北京、东京还是巴黎", "东京、巴黎还是北京", "巴黎、北京还是东京")
prompts = map(orders) do order
    question = "法国的首都是$(order)？只输出城市名并加句号。"
    chat = apply_qwen3_chat_template(bundle.tokenizer, [(role="user", content=question)];
                                      enable_thinking=false)
    prepare_hf_scoring(bundle, chat; cache=:static, max_candidate_tokens=2)
end
options = ["北京。", "东京。", "巴黎。", "巴黎。"]
joint = decide_hf_continuation(prompts, options)
@show joint.winners joint.margins joint.reason joint.best_index

full = [score_hf_continuations(p, options) for p in prompts]
reference = continuation_consensus(full)
@assert joint.margins == reference.margins && joint.winners == reference.winners
@assert joint.reason === reference.reason && joint.best_index === reference.best_index
```

将预填充对象放进非空元组或向量。调用方应保证各提示词的词元 ID 含义一致。解码前会核对所有提示词的候选长度上限。分词器或输出词表宽度不同时会重新检查候选编码，允许填充后的词表宽度不同。只比较同一条提示词下两个答案的分差，不跨提示词累加原始分数。

按下表由上到下应用第一个满足的条件。单提示词没有首选分歧这一项。

| 条件 | `reason` | `best_index` |
|---|---|---|
| 任一提示词下两个不同答案并列第一 | `:tie` | `nothing` |
| 各提示词下的首选不一致 | `:disagreement` | `nothing` |
| 任一分差低于 `min_margin` | `:low_margin` | `nothing` |
| 首选一致且所有分差均达到阈值 | `:accepted` | 首选原始下标 |

`reports` 保留各提示词的独立决策，`winners` 和 `margins` 按提示词顺序排列，`decode_steps` 是各次解码步数之和。即使整体弃答，仍可查看每条提示词的排名。并列时按输入顺序列出候选。若已有完整打分结果，仍可直接用 [`continuation_consensus`](../../../src/generation/continuation_consensus.jl)。它只接受按原始输入顺序排列的完整报告。

## 静态 K/V 预留多少位置

长度为 P 的提示词已经产生第一个候选词元的分布。要给长度为 L 的答案打分，只需再写入 L − 1 个词元，最后一个词元的概率直接从上一步的输出读取。

| 入口 | 静态缓存容量 |
|---|---|
| 文本模型包直接调用 `score_hf_continuations`、`top_hf_continuations`、`decide_hf_continuation` | P + 本次最长候选长度 − 1 |
| `prepare_hf_scoring` | P + `max_candidate_tokens` − 1 |
| `init_static_kv_cache`、`XLAKVDecoder` | 默认使用模型窗口，可传 `capacity` |

手动指定的 `capacity` 必须是 1 到模型窗口大小之间、可由 `Int32` 表示的整数，不能传入布尔值。静态缓存的 `max_seq_len` 表示物理槽位数，`model_max_seq_len` 记录模型窗口。达到容量后继续写入会报错。重置 XLA 解码器只清除逻辑位置，保留原始容量和可复用的编译结果。动态缓存的分配方式保持不变。

## 真实权重对照

[实测脚本](../../../benchmarks/qwen3_continuation_decisions.jl)使用 Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`、Float32、4,096 词元窗口、Julia 1.12.6、Zen 4 CPU 和单线程 OpenBLAS，以 `-O0` 运行。

单条提示词共 29 个词元。上例中最长候选有 2 个词元，只需 30 个位置。对照组将候选长度上限设为 4,068，预留整窗。脚本直接对各层的键和值数组求字节数总和。

| 预留方式 | 槽位 | K/V 字节 | MiB |
|---|---:|---:|---:|
| 整窗 | 4,096 | 939,524,096 | 896 |
| 按需 | 30 | 6,881,280 | 6.5625 |

两次的完整报告逐项相同，包含每个候选的全部词元分数、首选下标和解码次数。这里的字节数只包含持有的 K/V 数组，未计入模型权重、提示词分布、运行时和临时数组。

两个“巴黎。”在完整排名里占据前两名，下标为 8 和 9。去重后排名前两位的是第 8 项“巴黎。”和第 1 项“北京。”，对数概率总分相差 6.648019。把阈值设为比分差大一个浮点间隔时，结果为 `:low_margin`。

| 同一预填充对象，9 个候选 | 解码步数 | 用时中位数（秒） | 累计分配量中位数（字节） |
|---|---:|---:|---:|
| 完整打分后调用 `continuation_consensus`，首次 | 8 | 10.756 | 104,162,080 |
| `decide_hf_continuation`，首次 | 4 | 3.366 | 52,101,520 |
| 完整打分后调用 `continuation_consensus`，独立进程复测 | 8 | 5.162 | 104,162,080 |
| `decide_hf_continuation`，独立进程复测 | 4 | 2.675 | 52,101,520 |

预热后交替测量三轮，包括候选编码和解码，排除权重加载与提示词预填充。首次测量与其他测试共用 CPU，复测时负载较低。两次计时差异明显，耗时只供本例参考。候选分数相近时，仍可能需要走遍全部前缀。累计分配量也不能直接换算成峰值内存。

三条提示词只改变问题中的选项顺序。候选列表保持不变，得到首选下标 `[1, 3, 3]`，对应“北京。”、“巴黎。”和“巴黎。”。分差依次约为 1.261、3.021 和 7.992。完整打分解码 9 步，直接决策解码 7 步，两条路径都返回 `:disagreement`，没有选择多数答案。这个检查能发现对提示词的敏感性，无法保证事实正确。

## 前 K 名的内存分配

[合成基准](../../../benchmarks/top_continuation_allocations.jl)用 8,192 条共享前缀的候选取前 8 名。现在用同一份临时向量累积逐词元分数，只在候选进入堆时保存分数。堆满后复用被淘汰项的向量，重复答案仍拥有独立的分数数组。单词元分支保持原样。

与提交 `4599294` 在同一进程交替执行 31 轮。下表为 Julia 默认优化级别下的分配字节中位数。搜索部分接收已校验的词元路径，完整调用还包含校验、输入复制及加锁。两者均在预填充后执行，模拟解码器只返回预先构造的分数。

| 候选分布 | 搜索原版 | 搜索新版 | 完整调用原版 | 完整调用新版 |
|---|---:|---:|---:|---:|
| 单词元 | 321,032 | 321,032 | 910,928 | 910,928 |
| 两词元，前八项领先 | 724,040 | 68,680 | 1,445,008 | 789,648 |
| 两词元，不断替换入选项 | 724,056 | 68,696 | 1,445,024 | 789,664 |
| 32 词元 | 2,726,840 | 105,400 | 5,413,888 | 2,792,448 |
| 32 词元，每条重复四次 | 761,256 | 105,896 | 3,448,304 | 2,792,944 |

32 词元无重复时，搜索部分的累计分配量下降约 96.1%，完整调用下降约 48.4%，完整调用中位耗时从 6.10 毫秒降至 4.44 毫秒。四次重复时，搜索部分中位耗时从 2.49 毫秒升至 2.54 毫秒，完整调用从 4.34 毫秒降至 3.95 毫秒。分配量减少不保证每一段都更快。长答案被短答案替换后，向量底层仍可能保留部分空闲容量。

## 回归范围

本轮共通过 39,298 项检查。重复运行同一文件只计一次，独立的基准断言未计入。

| 测试范围 | 通过 |
|---|---:|
| 第 2 章缓存、解码和训练，含 111 项 Reactant XLA CPU 检查 | 433 |
| 第 9、10 章文本、采样、预填充和 GPT-2 | 1,766 |
| 第 19、25 章 BF16 与 MoE 卸载 | 1,017 |
| Episode 09 和 10 视觉回归 | 14,282 |
| 第 199、202、203 章独立压力测试 | 21,800 |

- [静态缓存](../../../test/episodes/episode01_transformer_and_training_foundations/chapter02_gpt_xla_kv_cache/test_bounded_static_cache.jl)检查绝对位置与旋转位置编码、批量输入、物理字节数、越界拒绝、跨模型窗口误用和 CPU XLA 重置后的编译复用。
- [文本决策](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_decisions.jl)核对动态与静态缓存、单次和重复调用、输入预检、分差临界值、报告所有权以及多线程共享提示词。GPT-2、Qwen3 BF16 和微型 MoE 卸载会话也加入完整打分对照。
- [视觉决策](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter203_qwen3_continuation_decisions/test_qwen3_vl_continuation_decisions.jl)覆盖 BF16 并列、混合图像与视频、多轮查询及视觉塔调用次数。
- [独立压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter203_qwen3_continuation_decisions/stress_continuation_decisions.jl)比较 128 组三提示词下两种排序的排名、分差、解码调用次数和最终决定，另测分词不一致与不同输出宽度。

本轮仅执行 CPU 专项，未运行全仓测试、GPU 或大型 MoE 实测。真实 Qwen3-VL-2B 权重测试因未设置 `LIFEAI_QWEN3_VL_2B_MODEL_DIR` 跳过 1 项，未运行需要外部参考文件的 GPT-2 与 Qwen3 采样对照。Julia 1.12 下视觉测试在图片依赖首次加载时仍会给出 `PNGFiles.save` 兼容性警告。

## 复现

在仓库根目录执行。仅第一条 Julia 命令使用本地的 Qwen3-0.6B 权重目录。分配量对照从项目历史中读取上一版源码，需要本地包含该提交。BF16 与 XLA 命令中的 CPU 选项针对本次 x86 环境。

```bash
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 benchmarks/qwen3_continuation_decisions.jl "$MODEL_DIR"
(
    baseline=$(mktemp)
    trap 'rm -f "$baseline"' EXIT
    git show 4599294:src/generation/hf_top_continuations.jl > "$baseline" &&
        julia --project=. benchmarks/top_continuation_allocations.jl "$baseline"
)
julia --project=. -O0 test/runtests_qwen3_vl.jl
julia --project=. -O0 test/episodes/episode10*/chapter199*/stress_shared_prefixes.jl
julia --project=. -O0 test/episodes/episode10*/chapter202*/stress_top_continuations.jl
julia --project=. -O0 test/episodes/episode10*/chapter203*/stress_continuation_decisions.jl
julia --project=. -O0 -t4 -e '
    using Test, Random, Lux
    import LifeAI
    @testset "Text" begin
        for file in ARGS
            include(abspath(file))
        end
    end
' test/episodes/episode02*/chapter09*/test_hf_continuations.jl \
    test/episodes/episode02*/chapter09*/test_reusable_scoring.jl \
    test/episodes/episode02*/chapter09*/test_top_continuations.jl \
    test/episodes/episode02*/chapter09*/test_continuation_decisions.jl \
    test/episodes/episode03*/chapter10*/test_gpt2_hf_parity.jl \
    test/episodes/episode02*/chapter09*/test_qwen3_sampling_inference.jl \
    test/episodes/episode02*/chapter09*/test_prefill_tail.jl
LIFEAI_TEST_XLA=true julia --project=. -O0 -Cnative,-avx512bf16 -e '
    using Test, Random, Lux
    import LifeAI
    @testset "Static cache" begin
        for file in ARGS
            include(abspath(file))
        end
    end
' test/episodes/episode01*/chapter02*/test_bounded_static_cache.jl \
    test/episodes/episode01*/chapter02*/test_kv_cache.jl \
    test/episodes/episode01*/chapter02*/test_static_prefix.jl \
    test/episodes/episode01*/chapter02*/test_xla_kv_cache.jl
julia --project=. -O0 -Cnative,-avx512bf16 -e '
    using Test, Random, Lux
    import LifeAI
    @testset "BF16 and MoE" begin
        for file in ARGS
            include(abspath(file))
        end
    end
' test/episodes/episode05*/chapter19*/test_qwen3_cuda_deployment.jl \
    test/episodes/episode06*/chapter25*/qwen3_moe_offload_contract_test.jl
```
