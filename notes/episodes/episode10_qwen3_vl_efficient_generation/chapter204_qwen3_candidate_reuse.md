# Chapter 204 — 跨提示词复用候选与生成约束

[Episode 10](README.md) · [候选集](../../../src/generation/hf_candidates.jl) · [打分](../../../src/generation/hf_continuations.jl) · [决策](../../../src/generation/continuation_decisions.jl) · [受限生成](../../../src/generation/hf_token_sequences.jl)

处理一批分类请求时，问题经常换，标签却相同。[第 201 章](chapter201_qwen3_reusable_scoring.md)的 `prepare_hf_scoring` 保留提示词的预填充结果。本章的 `prepare_hf_candidates` 保留候选的词元 ID、排序和重复项的位置。两者可以分别使用，也可以组合。

## 同一组答案的四种用法

以下代码使用 Qwen3-0.6B 模型包 `bundle`。输入中故意写了两次“巴黎。”，方便观察不同接口如何处理重复项。

```julia
using LifeAI

labels = ["北京。", "东京。", "巴黎。", "巴黎。"]
answers = prepare_hf_candidates(bundle, labels)
messages = [(role="user", content="法国的首都是哪座城市？只输出城市名并加句号。")]
text = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
prompt = prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=answers.longest)

scores = score_hf_continuations(prompt, answers)
top = top_hf_continuations(prompt, answers; k=2)
choice = decide_hf_continuation(prompt, answers)
generated = generate_hf_text(bundle, text; cache=:static, strategy=:greedy,
    allowed_token_sequences=answers, max_new_tokens=answers.longest)

@assert scores == score_hf_continuations(prompt, labels)
@show top.indices choice.indices choice.margin generated.completion
```

| 调用 | 重复项处理 | 本例结果 |
|---|---|---|
| 完整打分 | 保留每个输入位置 | 返回 4 行，第 3、4 行分数相同 |
| 前两名 | 重复答案可以各占一个位置 | 下标 `[3, 4]` |
| [分差决策](chapter203_qwen3_continuation_decisions.md) | 每条词元序列只取首次出现的位置 | 下标 `[3, 1]`，分差约 6.648 |
| [受限生成](chapter198_qwen3_token_sequences.md) | 相同路径合并 | 输出“巴黎。”，以 `:sequence` 停止 |

完整打分比较整条答案的总分或均值。受限贪心生成在每一步选当前分数最高的合法词元，两种算法可能选出不同答案。上例还核对了传入原始词元路径、首次使用候选集和再次使用同一候选集的生成 ID、输出文本及逐步轨迹。

## 如何准备候选

| 调用 | 适用场景 |
|---|---|
| `prepare_hf_candidates(bundle, labels)` | Qwen3 或 GPT-2 模型包，使用模型词表宽度 |
| `prepare_hf_candidates(tokenizer, labels)` | 只有 Qwen3 或 GPT-2 分词器，无需加载模型 |
| `prepare_hf_candidates(prompt, labels)` | 已有 `HFScoringPrompt`，同时校验提示词允许的最大候选长度 |
| `prepare_hf_candidates(paths; vocab_size=width)` | 直接传入从 1 开始的 ID 序列。若包含字符串，另传 `tokenizer` |

- 输入使用非空向量或元组。每条候选可以是字符串、非空 ID 向量或元组。字符串单独编码，不补空格或 EOS。所有候选的 ID 总数上限为 1,000,000，重复项也计入。
- `length(answers)` 保留重复项，`answers.longest` 是最长序列的词元数。`answers[i]` 和 `collect(answers)` 返回独立副本。修改原始列表、取出的 ID 或某次报告，不影响后续调用。内部字段按只读处理。
- 集合只保存编码结果。更换模型时需确保同一 ID 仍表示同一个词元。每次调用会检查最大 ID 是否落在目标词表内，也会检查提示词长度限制。仅填充宽度不同的模型可以共享候选集。分词规则变化后应重新准备。若需要逐个分词器比较编码，请向多提示词决策传入原始字符串列表。
- 完整打分、前 K 名和分差决策可以自由切换 `ranking=:sum` 或 `:mean`。候选集不缓存模型输出。Qwen3-VL、BF16 和 MoE 卸载的打分入口也能消费已准备的词元序列。

## 复用的边界

候选初始化时进行一次稳定的字典序排序。相同序列排在一起，首次出现的输入位置排在最前。根据相邻项是否相同，生成去重后的原始下标和相应的排序索引。完整打分和前 K 名仍使用全部候选，分差决策直接用去重后的索引。评分时按请求建立搜索栈、分数缓冲区和返回行。

前缀树只在首次用作 `allowed_token_sequences` 时构建。构建受锁保护，成功后各请求共用只读节点，每条请求和每个批次列都拥有自己的游标。生成预算、停止词元和其他约束仍需逐次检查。若一条答案是另一条的真前缀，生成无法确定在该位置停止还是继续，因此会拒绝整组约束。打分不受影响。

```julia
paths = prepare_hf_candidates([[1, 2], [1], [1, 2]]; vocab_size=4)
@assert length(paths) == 3 && paths.longest == 2
copy_of_first = paths[1]
empty!(copy_of_first)
@assert paths[1] == [1, 2]
# [1] 是 [1, 2] 的真前缀。这一组可用于打分，不能用作生成约束。
```

候选集适合反复查询。若只打分一次，直接提供原始列表即可。准备集合需要额外存储 ID 与索引，首次受限生成还需构建并保留前缀树。只用打分时不会产生这部分建树开销。

## Qwen3-0.6B 真实权重对照

[实测脚本](../../../benchmarks/qwen3_candidate_reuse.jl)使用修订版 `c1899de289a04d12100db370d81485cdf75e47ca` 的 Float32 权重，模型窗口 256，关闭思考模式。运行时使用 `-O0`，候选是 10 个数字、52 个大小写英文字母，最后再加一份“5”。这 63 项各占一个词元，全部可以读取提示词最后一列的分数，解码步数均为 0。

准备候选集一次的中位耗时为 162.09 微秒，累计分配 140,448 字节。脚本预热后交替执行 31 轮，每项均先核对完整报告相等。表中显示最终独立进程的中位数。两条路径共用已预填充的提示词，计时不含模型加载、提示词预填充和候选集的一次性准备。

| 操作 | 每次传字符串（微秒） | 复用候选集（微秒） | 原始分配（字节） | 复用分配（字节） |
|---|---:|---:|---:|---:|
| 完整打分 | 160.03 | 13.36 | 150,104 | 18,488 |
| 前 5 名 | 156.56 | 6.88 | 138,656 | 3,536 |
| 两个提示词的分差决策 | 239.49 | 47.12 | 181,888 | 39,304 |

本例主要节省了重复分词和输入整理。共享主机上的耗时会波动，也不能据此推算包含权重加载、预填充或多步解码的端到端速度。

对“2+3 等于几？”和“3+2 等于几？”都要求只输出一个数字。完整提示词见脚本。两次首选分别是“2”和“3”，都没有选对“5”。原始列表和复用后的候选集都得到下标 `[3, 4]`、分差约 `[5.921, 4.163]` 和 `:disagreement`。这个例子也说明分差大不能保证答案正确。

## 2,048 条候选的合成对照

[合成基准](../../../benchmarks/hf_candidate_reuse.jl)在默认优化级别下使用打乱后的 ID 列表。候选共 2,048 条，每条 24 个词元，前 23 个相同，末位各不相同。模拟解码器复用同一列分数，不执行模型前向。基准在预热后交替运行 31 轮，保留各次返回值至计时结束，防止编译器省去未使用的输出。

准备候选的中位耗时为 1,081.98 微秒，累计分配 590,608 字节。首次用新集合初始化生成约束另需 370.52 微秒和 88,928 字节。下表列出后续每次调用的中位数。

| 操作 | 原始 ID 列表（微秒） | 复用（微秒） | 原始分配（字节） | 复用分配（字节） |
|---|---:|---:|---:|---:|
| 完整打分 | 2,774.75 | 1,721.15 | 1,492,424 | 1,443,056 |
| 前 8 名 | 1,953.69 | 541.80 | 604,024 | 33,952 |
| 分差决策 | 2,134.80 | 529.60 | 710,376 | 30,944 |
| 仅初始化生成约束 | 1,150.60 | 0.24 | 646,096 | 64 |

完整打分仍要为每一行返回独立的 ID 和分数数组，分配量只下降约 3.3%。前 8 名只复制入选行的 ID，分配量下降约 94.4%。生成约束的 64 字节来自每次请求的独立分数缓冲区，这项测量不含生成游标推进、解码和文本输出。

另外两组对照保持 2,048 条输入。单词元列表的分差决策从 250.41 微秒降至 91.49 微秒。24 词元、每条重复四次时，分差决策从 842.09 微秒降至 315.32 微秒。候选的数量、长度和重复比例会改变准备成本与收益。以上字节数均为单次调用的累计分配量，不能直接推算常驻或峰值内存。

## 回归范围

本轮通过 130,491 项检查。同一文件多次运行只计最终版本，基准脚本的断言单独核对。

| 范围 | 通过 |
|---|---:|
| 第 9、10 章文本、采样和预填充 | 1,967 |
| 第 19、25 章 BF16 和 MoE 卸载 | 1,038 |
| Episode 09、10 视觉回归 | 14,348 |
| 第 199、202、203 章独立压力测试 | 21,800 |
| 第 204 章候选打分压力测试 | 4,660 |
| 第 204 章生成约束压力测试 | 86,678 |

- [候选集接口](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_candidate_reuse.jl)检查重复项、输入快照、取出副本、跨词表宽度、预检失败不解码、多提示词并发和分词调用计数。GPT-2 另有字节级 BPE 与学习式位置编码对照。
- [生成约束](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_candidate_constraints.jl)核对贪心、指定抽样值、停止词、回调、词元预算与约束冲突。首次建树由 12 个任务竞争，逐步核对可用词元。
- [视觉模型](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter204_qwen3_candidate_reuse/test_qwen3_vl_candidate_reuse.jl)覆盖图像和视频、动态和静态缓存、批量请求覆盖共享选项、各列独立停止及缓存复用。第 19、25 章另测 BF16 与 MoE 卸载。
- [打分压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter204_qwen3_candidate_reuse/stress_candidate_reuse.jl)逐项比较报告、访问过的分支及其顺序，包含 96 组随机树、4,096 项并列和 16,384 个词元的长前缀。
- [约束压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter204_qwen3_candidate_reuse/stress_candidate_constraints.jl)直接枚举 4,096 组候选的合法后继和停止位置，另测 256 个任务同时使用一份候选集。

本轮运行 CPU 专项，未执行全仓测试、真实 GPU 或大型 MoE 测试。未提供真实 Qwen3-VL-2B 权重目录，跳过 1 项检查。外部 GPT-2 与 Qwen3 采样参考文件未提供。视觉套件在首次写入图片时仍有上游 `PNGFiles.save` 的 Julia 1.12 兼容性警告。

## 复现

在仓库根目录执行。第一条命令中的 `MODEL_DIR` 指向本地 Qwen3-0.6B 检查点，其他命令使用合成分数或测试夹具。实测用 Julia 1.12.6、Zen 4 CPU、单线程 OpenBLAS，保留已有编译缓存。BF16 命令中的 CPU 选项针对本机 x86 环境。

```bash
export OPENBLAS_NUM_THREADS=1
julia --project=. --compiled-modules=existing -O0 benchmarks/qwen3_candidate_reuse.jl "$MODEL_DIR"
julia --project=. --compiled-modules=existing benchmarks/hf_candidate_reuse.jl
julia --project=. -O0 test/runtests_qwen3_vl.jl
julia --project=. -O0 test/episodes/episode10*/chapter199*/stress_shared_prefixes.jl
julia --project=. -O0 test/episodes/episode10*/chapter202*/stress_top_continuations.jl
julia --project=. -O0 test/episodes/episode10*/chapter203*/stress_continuation_decisions.jl
julia --project=. test/episodes/episode10*/chapter204*/stress_candidate_reuse.jl
julia --project=. -O0 -t4 test/episodes/episode10*/chapter204*/stress_candidate_constraints.jl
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
    test/episodes/episode02*/chapter09*/test_candidate_constraints.jl \
    test/episodes/episode02*/chapter09*/test_candidate_reuse.jl \
    test/episodes/episode03*/chapter10*/test_gpt2_hf_parity.jl \
    test/episodes/episode02*/chapter09*/test_qwen3_sampling_inference.jl \
    test/episodes/episode02*/chapter09*/test_prefill_tail.jl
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
