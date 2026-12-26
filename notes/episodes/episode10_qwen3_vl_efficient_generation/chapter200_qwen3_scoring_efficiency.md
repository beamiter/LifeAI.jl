# Chapter 200 — 候选打分效率与提示词一致性

[Episode 10](README.md) · [文本预填充](../../../src/generation/kv_cache.jl) · [视觉打分](../../../src/generation/qwen3_vl_scoring.jl) · [MoE 卸载会话](../../../src/generation/qwen3_moe_offload.jl) · [一致性检查](../../../src/generation/continuation_consensus.jl)

[第 199 章](chapter199_qwen3_continuation_scoring.md)让多个答案共享提示词和候选前缀。对一个长提示词，预测第一个答案词元只需要最后一列分数。旧的文本预填充仍然会把每个位置的隐藏状态投影到整个词表。本章先减少这部分工作，再检查同一个问题换一种问法时，首选答案能否保持一致。

## 文本预填充

```julia
using LifeAI

model, ps, st = bundle.model, bundle.parameters, bundle.states
prompt = LifeAI.encode(bundle.tokenizer, "法国的首都在哪里？"; add_special_tokens=false)
cache = init_kv_cache(model)
logits, kv, state = prefill(model, ps, st, prompt, cache; logits_to_keep=1)
@assert size(logits) == (model.vocab_size, 1, 1)
@assert kv.position == length(prompt)
```

`prefill` 接受动态或静态缓存。提示词长度为 N 时，默认 `logits_to_keep=0` 返回全部 N 列。指定 1 至 N 的整数 k，输出形状为 `(词表大小, k, 批量大小)`。非法值在传输词元和写入缓存之前被拒绝。

所有 Transformer 层仍处理完整前缀。只有最后的归一化和词表投影使用末尾 k 个位置，因此 K/V 的内容、缓存位置和下一步解码所需的上下文都得以保留。

- `generate_cached`、`generate_hf_text` 的动态和静态缓存路径，以及 `score_hf_continuations` 自动使用最后一列。改变矩阵的形状可能带来少量浮点误差，近似并列时可能影响词元选择。
- `generate_hf_text(...; cache=:full)` 仍执行无缓存的完整前向计算。原有的动态、静态 XLA 编译入口仍然返回全部提示位置。

### 真实权重基准

[预填充基准](../../../benchmarks/qwen3_prefill_tail.jl)使用 Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`，Float32、96 个提示词元、151,936 项词表、批量大小 1。环境为 Julia 1.12.6、Zen 4 CPU、单线程 OpenBLAS、`-O0`。在同一进程中先核对结果，再交替测量完整与末位投影，每种模式各取预热后三次测量的中位数。

| 缓存 | 全部位置（秒） | 仅末位（秒） | 全部位置分配（字节） | 仅末位分配（字节） |
|---|---:|---:|---:|---:|
| 动态 | 4.028 | 3.152 | 633,938,448 | 575,808,440 |
| 静态 | 3.462 | 3.036 | 634,154,880 | 576,026,960 |

返回的词表分数数组由 58,343,424 字节减至 607,744 字节，大小变为原来的 1/96。整个预填充过程的分配量则下降约 9.2%。两种缓存下，末位分数与完整投影最后一列的最大绝对误差均为零，逐层 K/V 有效区与追加下一个词元后的分数也都完全一致。

测量范围只含 `prefill`，不含初始化缓存、分词、结果核对或后续解码。分配量统计整次调用累计新分配的内存，不代表峰值。样本量较小，且共享主机同期运行其他测试，耗时仅供参考。

## 视觉静态缓存

```julia
scores = score_hf_qwen3_vl(vision, decoder, tokenizer, messages, ["红色", "蓝色"];
                            cache=:static, ranking=:mean)
```

`score_hf_qwen3_vl` 和 `score_hf_qwen3_vl_tokens` 默认使用动态缓存。选择 `:static` 时，单条请求只分配一套 K/V 缓冲区，容量等于提示词长度加最长候选长度减一。候选的最后一个词元只需要读取模型给它的分数。图像和视频特征提取、提示词预填充各执行一次。

前缀树切换分支时，解码器先恢复父节点的逻辑位置，再覆写下一槽位。所有分支沿用同一提示词的 mRoPE 偏移。[回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter200_qwen3_scoring_efficiency/test_qwen3_vl_static_scoring.jl)在回退时主动把废弃槽位填成 NaN。静态结果与动态结果逐项一致，另用无缓存的完整前向计算独立核对每个词元的分数。

## MoE 专家缓存

```julia
scores = score_hf_qwen3_moe_offload!(session, prompt_ids, paths; ranking=:sum)
traffic = qwen3_moe_expert_cache_stats(session)
@assert session.position == length(prompt_ids)
```

卸载会话不加载分词器，提示词和候选均使用从 1 开始的词元 ID。打分完成时只有提示词前缀有效，之后可直接追加选中的词元。输入校验失败保持原会话，执行期间发生错误则把逻辑位置归零。访问专家的统计覆盖本次请求中实际执行的所有分支，回到父节点时无需回退专家缓存。

[小型 MoE 测试](../../../test/episodes/episode06_qwen3_moe_and_model_expansion/chapter25_qwen3_moe_gpu_offload/qwen3_moe_offload_contract_test.jl)使用 2 个提示词元、6 条候选和 6 个不同的非空真前缀。首次评分有 8 次缓存未命中和 24 次命中，读取 1,152 字节专家权重。相同请求再次执行时 32 次访问全部命中。将容量减半并启用重叠读取后，测试触发了淘汰，候选分数和接续解码仍与参考一致。这里的计数来自 CPU 测试模型。

## 换一种问法会怎样

将多次打分结果传给 `continuation_consensus`，即可要求各次评分有明确且一致的首选。它直接读取已有分数，不重新运行模型。也可以只传一份报告检查分差。

```julia
reports = [score_hf_continuations(bundle, prompt, labels) for prompt in prompts]
decision = continuation_consensus(reports; min_margin=0.5)
selected = isnothing(decision.best_index) ? nothing : labels[decision.best_index]
```

使用同一分词器、相同候选顺序和相同的 `ranking`。每次评分至少要有两个不同的候选。重复的词元路径只计一次。如果同一路径的重复分数不一致，函数会报错。返回的 `winners` 和 `margins` 按报告顺序记录每次的第一名下标，以及它与第二个不同答案的分差。

| 判定顺序 | `reason` | `best_index` |
|---|---|---|
| 任一报告有不同答案并列第一 | `:tie` | `nothing` |
| 各次首选不同 | `:disagreement` | `nothing` |
| 任一次分差低于门槛 | `:low_margin` | `nothing` |
| 其余情况 | `:accepted` | 共同首选在候选列表中的首次出现位置 |

`min_margin` 默认为零，恰好达到门槛时通过分差检查。使用 `:sum` 时分差是两条候选的自然对数概率之差，使用 `:mean` 时分差按词元平均。示例中的 0.5 仅用于展示接口。实际门槛需要根据任务和验证数据确定。不同提示下都得到同一答案仍有可能答错。

### Qwen3-0.6B 真实样例

[示例](../../../examples/qwen3_prompt_consensus.jl)使用上述同一份 Float32 权重、静态缓存和关闭思考模式的聊天模板。每次提问都要求只输出城市名并加句号。只轮换问题中的城市顺序，传给打分函数的列表始终为 `["北京。", "东京。", "巴黎。"]`。

| 问题中的顺序 | 北京。 | 东京。 | 巴黎。 | 首选 | 分差 |
|---|---:|---:|---:|---|---:|
| 北京、东京还是巴黎 | −4.052 | −11.336 | −5.312 | 北京 | 1.261 |
| 东京、巴黎还是北京 | −7.515 | −7.163 | −4.142 | 巴黎 | 3.021 |
| 巴黎、北京还是东京 | −10.688 | −16.949 | −2.696 | 巴黎 | 7.992 |

第一种顺序复现了第 199 章的错误选择。另外两次选对了巴黎。即使使用默认的零分差门槛，三份报告的首选也未达成一致，因此得到 `reason=:disagreement` 和 `best_index=nothing`。调用方可以据此请求核实，或交给独立知识来源判断。这个例子只说明检测到了顺序敏感性。

重新运行[第 199 章的 JSON 示例](../../../examples/qwen3_continuation_scoring.jl)，动态与静态缓存的候选总分、首选及解码次数均保持原值。两条路径相对独立无缓存前向的逐词元最大绝对误差均约为 `1.68e-5`。

## 验证范围

Julia 1.12.6 的 CPU 回归合计通过 16,329 项。文本、缓存和 MoE 的 9 个测试文件通过 2,470 项，Episode 09 和 10 通过 13,859 项，另有 1 项真实视觉权重检查按配置跳过。重复执行只计最后一次。以下额外的编译检查和随机对照未计入总数。

- [预填充测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_prefill_tail.jl)覆盖动态与静态、单条与批量、RoPE 与学习式绝对位置、共享及独立输出权重。另在 CPU 上实际编译并运行 Reactant 动态和静态预填充，5 项兼容性检查通过。
- [一致性测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_hf_continuations.jl)覆盖重复项、并列、报告不一致、阈值端点及无效数据。额外生成 4,096 组随机报告，对每组应用 5 个分差门槛。20,480 次结果均与先按路径去重再完整排序的独立实现一致。
- 未运行全仓测试。未使用真实 GPU、Qwen3-VL-2B 或 Qwen3-30B-A3B 权重。Qwen3 和 GPT-2 外部文本参考目录未配置。Julia 1.12 视觉测试仍有一条来自图片依赖的 `PNGFiles.save` 兼容性警告。

## 复现

在仓库根目录运行。前三个命令使用本地 Qwen3-0.6B 目录，其余为 CPU 夹具测试。

```bash
export OPENBLAS_NUM_THREADS=1
julia -O0 --project=. benchmarks/qwen3_prefill_tail.jl "$LIFEAI_QWEN3_MODEL_DIR"
julia -O0 --project=. examples/qwen3_prompt_consensus.jl "$LIFEAI_QWEN3_MODEL_DIR"
julia -O0 --project=. examples/qwen3_continuation_scoring.jl "$LIFEAI_QWEN3_MODEL_DIR"
julia -O0 --project=. test/runtests_qwen3_vl.jl
julia -O0 --project=. -e '
    using Test, Random, Lux
    import LifeAI
    @testset "Chapter 200" begin
        for file in ARGS
            include(abspath(file))
        end
    end
' test/episodes/episode01*/chapter02*/test_kv_cache.jl \
    test/episodes/episode02*/chapter06*/test_qwen3_gqa_qknorm.jl \
    test/episodes/episode02*/chapter08*/test_qwen3_tokenizer_text_generation.jl \
    test/episodes/episode02*/chapter09*/test_qwen3_sampling_inference.jl \
    test/episodes/episode02*/chapter09*/test_hf_continuations.jl \
    test/episodes/episode02*/chapter09*/test_prefill_tail.jl \
    test/episodes/episode03*/chapter10*/test_gpt2_hf_parity.jl \
    test/episodes/episode06*/chapter25*/qwen3_moe_offload_contract_test.jl \
    test/episodes/episode06*/chapter26*/qwen3_moe_expert_cache_contract_test.jl
```
