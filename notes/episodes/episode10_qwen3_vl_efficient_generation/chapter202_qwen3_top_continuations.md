# Chapter 202 — 精确筛选前 K 个候选与 MoE 提示词复用

[Episode 10](README.md) · [候选筛选](../../../src/generation/hf_top_continuations.jl) · [完整打分](../../../src/generation/hf_continuations.jl) · [MoE 卸载](../../../src/generation/qwen3_moe_offload.jl)

[第 201 章](chapter201_qwen3_reusable_scoring.md)让多次打分共用提示词。如果调用方只关心最有可能的几个答案，还可以少算一部分候选。以“巴黎。”和“东京。”为例，假如“巴黎。”的总分已经高于“东京”这个前缀的总分，那么即使模型在“东京”后给句号 100% 的概率，“东京。”也追不上。

## 使用方法

```julia
using LifeAI

messages = [(role="user", content="法国的首都是哪座城市？只输出城市名并加句号。")]
text = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
labels = ["北京。", "东京。", "伦敦。", "纽约。", "柏林。", "罗马。", "上海。", "巴黎。"]

top = top_hf_continuations(bundle, text, labels; cache=:static)
answer = labels[only(top.indices)]

# Qwen3-0.6B 的分词器将这里的每个答案编码为两个词元。
prompt = prepare_hf_scoring(bundle, text; max_candidate_tokens=2, cache=:static)
ranked = top_hf_continuations(prompt, labels; k=3, ranking=:mean)
full = score_hf_continuations(prompt, labels; ranking=:mean)
order = sortperm([row.mean_logprob for row in full.results]; rev=true)
@assert ranked.indices == order[1:3]
@assert ranked.results == full.results[ranked.indices]
```

Qwen3 和 GPT-2 可以直接传入模型包、提示词和候选。若提示词不变，可用下表中的入口准备一次，再按上例调用 `top_hf_continuations(prompt, candidates; k, ranking)`。

| 准备函数 | 输入 | 候选 |
|---|---|---|
| [`prepare_hf_scoring`](../../../src/generation/hf_scoring_prompt.jl) | Qwen3 或 GPT-2 文本模型包、提示词 | 文本或词元 ID |
| [`prepare_hf_qwen3_bf16_scoring`](../../../src/generation/qwen3_deployment.jl) | BF16 模型包或会话、提示词 | 文本或词元 ID |
| [`prepare_hf_qwen3_vl_scoring`](../../../src/generation/qwen3_vl_scoring.jl) | 视觉与文本参数、分词器、图像或视频消息 | 文本或词元 ID |
| `prepare_hf_qwen3_vl_token_scoring` | 文本参数、词元、位置布局及相应视觉特征 | 词元 ID |
| `prepare_hf_qwen3_moe_offload_scoring` | MoE 卸载会话、提示词元 ID | 词元 ID |

- `k` 默认为 1，必须是 1 到候选数量之间的整数。重复项分别占一个名额，分数相同时保留输入顺序。所有候选都会先经过输入校验，包括最终剪掉的分支。
- `indices` 按排名给出从 1 开始的原始下标。`results[j]` 对应输入的第 `indices[j]` 项，含 `token_ids`、`token_logprobs`、`logprob` 和 `mean_logprob`。另返回 `prompt_ids`、`ranking` 和实际解码步数 `decode_steps`。
- 默认 `ranking=:sum` 比较自然对数概率总和，`:mean` 比较每词元均值。候选字符串单独编码，请保留所需的前导空格。分数使用完整词表，末尾不会自动添加 EOS。
- 若需要每个候选的分数或[跨提示词一致性检查](../../../src/generation/continuation_consensus.jl)，使用 `score_hf_continuations`。截取前 K 项可能遗漏第二个不同答案，且结果行号已经变成排名。`continuation_consensus` 会拒绝带有 `indices` 的排名报告。

## 在什么条件下可以跳过解码

设某个前缀已累积的对数概率为 S，其下最长的完整候选长 L。每个尚未评分的词元贡献的对数概率都不大于零。

| 排序方式 | 后续候选的理论上界 | 原因 |
|---|---|---|
| 总和 | S | 追加词元只能使总分不变或变小 |
| 均值 | S / L | 对非正的总分，除以最长的候选长度给出最高可能均值 |

例如模型给第一条单词元答案的概率为 0.7，第二条四词元答案的首词元概率为 0.3。后面三个词元的条件概率若都接近 1，第二条的平均分约为 −0.301，高于第一条的 −0.357。按均值筛选时直接套用总分的上界会误删第二条。

实现先按词元顺序把同一前缀下的候选放在一起。每到一个节点，先给已经结束的答案打分，再优先检查有希望的子分支。维护一个至多含 K 项的最小堆，堆满后才有可用的第 K 名分数。准备解码前再次检查上界，只有严格低于第 K 名时才跳过。这样仍有机会找到得分相同但输入下标更早的答案。

浮点加法可能因归约顺序改变末位。前缀累加向上取相邻浮点数，并对最终求和的舍入保留余量。完成的答案和全量打分共用同一个求和与均值函数，包括所有词元得分相等时的处理。堆中按完整得分和原始下标决定最终顺序。

遍历使用显式栈，静态缓存按保存的父位置恢复，动态缓存保留仍有兄弟分支待处理的父状态。栈中父状态达到候选数的二进制位数后，优先处理较小的子树，限制同时保留的父状态数量。若所有候选均为单词元，直接对首词元分数执行稳定筛选，解码次数为零。分数接近、K 很大或所有答案长期共享前缀时，可能访问所有非空真前缀，额外的排序和堆操作也有成本。

## MoE 卸载会话

```julia
prepared = prepare_hf_qwen3_moe_offload_scoring(session, prompt_ids;
    max_candidate_tokens=maximum(length, paths))
best = top_hf_continuations(prepared, paths)
all_scores = score_hf_continuations(prepared, paths)
@assert only(best.indices) == all_scores.best_index
```

新对象使用会话的常驻权重、RoPE 表和 safetensors 文件索引。准备时从给定的提示词元重新预填充，不使用源会话中的旧 K/V 参与打分。私有缓存长度为提示词长度加候选长度上限减一，必须适合源会话的上下文窗口。评分期间应保持文件可读、权重不变。

每个对象的专家缓存初始为空，使用准备时源会话的专家预算、调度和读取策略。请为额外的专家缓存和暂存缓冲区预留内存。评分产生的访问、淘汰和读取统计保留在私有会话内。即使随后重设源会话或改变其专家缓存预算，已准备的对象仍能继续打分。

## 真实权重对照

[基准脚本](../../../benchmarks/qwen3_top_continuations.jl)使用 Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`，Float32，静态缓存容量 256。运行环境为 Julia 1.12.6、Zen 4 CPU、单线程 OpenBLAS、`-O0`。上例问题经过关闭思考模式的聊天模板处理后占 29 个词元。

| 任务 | 完整打分解码步数 | 只取前 K 名解码步数 | 保留的原始下标 |
|---|---:|---:|---|
| 八个城市名加句号，按总分取第一 | 8 | 1 | 8 |
| 九个 JSON 答案，按均值取前三 | 11 | 5 | 8、9、3 |

第一项选出“巴黎。”。第二项要求只输出含 `city` 字段的 JSON 对象。候选按上一例的城市顺序排列，最后再加一份巴黎。前两名都是 `{"city":"巴黎"}`，第三名是 `{"city":"伦敦"}`。两项都核对入选者的原始下标、词元 ID、逐词元对数概率、总分和均值，结果与完整打分一致。

计时只看第一项。两条路径都拿到同一份预填充对象和同一组字符串。完整打分本身已返回首选下标，未额外给它计入排序时间。计时包括候选编码、筛选与实际解码，不含加载和准备提示词。预热后交替测量三轮，取各项中位数。

| 同一提示词，八个候选 | 完整打分（秒） | 只取第一（秒） | 完整打分分配（字节） | 只取第一分配（字节） |
|---|---:|---:|---:|---:|
| 初次测量 | 6.772 | 0.830 | 159,253,600 | 19,940,160 |
| 最终脚本独立进程复测 | 6.624 | 0.745 | 159,253,600 | 19,940,048 |

两次测得的耗时比分别约为 8.16 和 8.89。累计分配量都减少约 87.5%，不代表峰值内存降幅。共享主机同时运行了其他测试，三轮测量只反映这道题在预填充后的候选打分开销。分数一致不意味着回答的准确率提升。

## 回归范围

本轮通过 35,433 项 CPU 检查，重复运行的同一文件只计一次。文本、采样、评估、BF16 和 MoE 共 2,346 项，Episode 09 和 10 共 14,109 项，第 199 章与本章的独立压力测试分别为 10,860 和 8,118 项。


- [文本和并发](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_top_continuations.jl)覆盖动态和静态缓存、文本与词元 ID 输入、提前校验、单词元列表、解码失败后恢复及共享提示词的多任务打分。另有 GPT-2 字节级 BPE 和 Qwen3 BF16 小型会话的对照。
- [视觉](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter202_qwen3_top_continuations/test_qwen3_vl_top_continuations.jl)用微型模型核对动态与静态分支回退、BF16 并列、重复项独立返回及图像视频多次查询只运行一次视觉塔。测试用计数器直接统计解码调用。
- [专家卸载](../../../test/episodes/episode06_qwen3_moe_and_model_expansion/chapter25_qwen3_moe_gpu_offload/qwen3_moe_offload_contract_test.jl)使用微型 safetensors 权重。源窗口 8 个位置，私有窗口 5 个位置。检查私有 K/V、专家条目、缓冲池、统计隔离和传输异常后的重试。
- [独立压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter202_qwen3_top_continuations/stress_top_continuations.jl)覆盖 256 棵随机候选树、四种数值类型、极端分数和连续分叉。1,024 个候选的宽树中，首词元已有明确的单词元冠军，两种排序的第一名都只需 0 步，完整打分需要 2,046 步。均值并列的深树则仍需解码 99,999 步。

未运行全仓测试或实际 GPU 测试。真实 Qwen3-VL-2B 权重检查因缺少目录而跳过 1 项。未使用大型 MoE 权重或外部 GPT-2、Qwen3 采样参考数据。Julia 1.12 的整套视觉测试仍报告图片依赖中的 `PNGFiles.save` 兼容性警告。

## 复现

在仓库根目录执行。只有第一条 Julia 命令需要本地的 Qwen3-0.6B 权重目录。BF16 测试中的 CPU 参数针对本次 x86 环境。

```bash
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 benchmarks/qwen3_top_continuations.jl "$MODEL_DIR"
julia --project=. -O0 test/runtests_qwen3_vl.jl
julia --project=. -O0 test/episodes/episode10*/chapter199*/stress_shared_prefixes.jl
julia --project=. -O0 test/episodes/episode10*/chapter202*/stress_top_continuations.jl
julia --project=. -O0 -t4 -e '
    using Test, Random, Lux
    import LifeAI
    @testset "Chapter 202" begin
        for file in ARGS
            include(abspath(file))
        end
    end
' test/episodes/episode02*/chapter09*/test_hf_continuations.jl \
    test/episodes/episode02*/chapter09*/test_reusable_scoring.jl \
    test/episodes/episode02*/chapter09*/test_top_continuations.jl \
    test/episodes/episode02*/chapter09*/test_qwen3_sampling_inference.jl \
    test/episodes/episode03*/chapter10*/test_gpt2_hf_parity.jl \
    test/episodes/episode07*/chapter37*/test_qwen3_task_quality.jl
julia --project=. -O0 -Cnative,-avx512bf16 -e '
    using Test, Random, Lux
    import LifeAI
    @testset "BF16 and MoE" begin
        for file in ARGS
            include(abspath(file))
        end
    end
' test/episodes/episode05*/chapter19*/test_qwen3_cuda_deployment.jl \
    test/episodes/episode06*/chapter25*/qwen3_moe_offload_contract_test.jl \
    test/episodes/episode06*/chapter26*/qwen3_moe_expert_cache_contract_test.jl
```
