# Chapter 206 — 多条提示词共用候选打分与前 K 名筛选

[Episode 10](README.md) · [完整打分](../../../src/generation/hf_scoring_prompt.jl) · [前 K 名](../../../src/generation/hf_top_continuations.jl) · [CPU 对照脚本](../../../benchmarks/hf_prompt_batch.jl)

一个分类任务中，每条输入都需要自己的答案。例如，同一组城市名可以分别回答法国、日本和中国的首都。现在把预填充好的提示词组成向量或元组，就能一次取得所有报告，顺序和输入一致。

## 每个问题保留自己的答案

以下代码使用已加载的 Qwen3-0.6B 模型包 `bundle`。和[第 205 章](chapter205_qwen3_distinct_top.md)一样，列表里有两个“巴黎。”，用来检验去重行为。

```julia
using LifeAI

questions = ["法国的首都是哪座城市？", "日本的首都是哪座城市？", "中国的首都是哪座城市？"]
cities = ["北京。", "东京。", "巴黎。", "巴黎。"]
answers = prepare_hf_candidates(bundle, cities)
prompts = map(questions) do question
    messages = [(role="user", content=question * "只输出城市名并加句号。")]
    text = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
    prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=answers.longest)
end

full = score_hf_continuations(prompts, cities)
top = top_hf_continuations(prompts, answers; k=2, distinct=true)
for (question, report, shortlist) in zip(questions, full, top)
    @assert report.best_index == first(shortlist.indices)
    @assert report.results[shortlist.indices] == shortlist.results
    println(question, " ", cities[shortlist.indices])
end
```

| 目的 | 调用方式 |
|---|---|
| 查看每条输入下全部候选的逐词元分数 | `score_hf_continuations(prompts, cities)` |
| 逐条选择 K 个不同选项 | `top_hf_continuations(prompts, answers; k=2, distinct=true)` |
| 比较同一道题的不同问法，首选不一致时拒答 | `decide_hf_continuation(prompts, answers; min_margin=1)` |

前两个接口总是返回报告向量，即使只传了 `(prompt,)`。直接传 `prompt` 仍会返回一份报告。上例中的三个问题本来就应有不同答案。只有在多条提示词表达同一任务时，才适合对完整报告调用 `continuation_consensus(full)`，或使用[分差决策](chapter203_qwen3_continuation_decisions.md)。

## 多条提示词共享哪些工作

1. **输入检查**。整组必须非空，所有成员都要是预填充对象。先按最小词表宽度检查词元 ID，再检查每条提示词的长度上限。只要有一个成员不满足要求，整组在第一次解码前就会报错。
2. **分词**。直接传字符串时，每个不同的分词器对象只编码一次候选列表。各分词器得到的 ID 序列和顺序必须一致。直接传 ID 或[已准备的候选集](chapter204_qwen3_candidate_reuse.md)会跳过分词，跨模型时需要调用者确认相同 ID 具有相同含义。
3. **排序和去重**。多词元候选共用一次前缀排序。前 K 名默认允许重复，`distinct=true` 只保留每条序列首次出现的位置。K 大于可用候选数时会报错。两种接口均支持 `ranking=:sum` 或 `:mean`。
4. **独立打分**。依次锁定每个提示词，使用该提示词自己的词表宽度、末位分布和 K/V。每次搜索独立决定哪些分支能跳过。相同提示词重复出现时仍按每个位置执行，返回的数组可以独立修改。这里复用的是候选处理工作，模型前向依旧按提示词执行。

## Qwen3-0.6B 实测

使用修订版 `c1899de289a04d12100db370d81485cdf75e47ca` 的 Float32 权重、256 个位置的窗口与静态缓存。三个问题分别用对数概率总和和逐词元均值排名。两种排名下，整组和逐条调用的完整报告都相等，包括逐词元分数和实际解码步数。

| 问题 | 第一名 | 第二名（去重） | 取前两名的解码步数 | 完整打分的解码步数 |
|---|---|---|---:|---:|
| 法国首都 | 巴黎 | 北京 | 2 | 3 |
| 日本首都 | 东京 | 北京 | 3 | 3 |
| 中国首都 | 北京 | 东京 | 3 | 3 |

为单独测量候选处理成本，保留三个问题的预填充结果，换成 63 个单词元标签。这些标签可以直接读取末位分数，无需解码。每个单元格依次列出三个问题合计的中位耗时（微秒）和累计分配量（字节），不含权重加载、预填充和候选集的一次性准备。

| 操作 | 逐条传字符串 | 整组传字符串 | 整组复用候选集 |
|---|---:|---:|---:|
| 完整打分 | 323.66 / 450,536 | 141.75 / 233,008 | 43.04 / 101,504 |
| 去重取前 5 名 | 318.19 / 427,208 | 120.64 / 191,056 | 13.81 / 50,216 |

## 真实分词器的开销

第一版用 Julia 的 `IdSet` 记录已处理的分词器。在 Qwen3-0.6B 上，三条提示词整组处理 63 个字符串的耗时高于逐条调用。采样栈显示，`push!` 会计算不可变分词器的对象哈希，连同它保留的原始词表 JSON 一起处理。合成基准直接用词元 ID，因此没有暴露这一问题。

最终版本先用 `===` 比较首个分词器。遇到其他分词器时，用小列表逐一检查是否已经处理过。通常一组只使用一个分词器。若每条提示词都有自己的分词器，身份比较次数最坏为提示词数的平方。

为了分离这部分成本，另用同一份真实分词器和三列固定合成分数，在同一 Julia 进程内对比修改前后。63 个单词元标签为 0–9、A–Z、a–z 和重复的“5”。使用 `-O0`，每项取 31 轮中位数。整组完整打分从 17.61 毫秒降到 0.40 毫秒，去重取前 5 名从 22.91 毫秒降到 0.32 毫秒。两次都不含模型推理。下方脚本使用最终实现，传入模型目录时会使用真实的末位分数。

## 八条提示词的合成基准

每条提示词有独立的分数列，模拟解码器反复使用这列分数。2,048 项候选共享 7 个词元的前缀，末位有 512 种取值，每个答案出现 4 次。脚本先逐字段核对报告相等，再比较逐条传入原始列表、整组传入原始列表和整组复用候选集三种方式。每行数字覆盖全部 8 条提示词。

| 操作 | 调用方式 | 中位耗时（毫秒） | 累计分配（字节） |
|---|---|---:|---:|
| 完整打分 | 逐条 | 24.93 | 7,602,256 |
| 完整打分 | 整组 | 14.48 | 7,257,528 |
| 完整打分 | 整组复用候选集 | 7.83 | 7,208,368 |
| 前 8 个不同答案 | 逐条 | 3.55 | 2,560,976 |
| 前 8 个不同答案 | 整组 | 0.99 | 401,160 |
| 前 8 个不同答案 | 整组复用候选集 | 0.68 | 96,576 |

完整打分需要为每一行返回独立的数组，因此总分配量只下降约 4.5%。取前 8 个不同答案时只复制入选行，整组处理原始列表比逐条调用少分配约 84.3%。

测试使用 Julia 1.12.6、Zen 4 CPU、单线程 OpenBLAS。预热后，原始列表的两种调用交替测量 31 轮，复用候选集单独测量 31 轮。累计分配为每轮的中位数，不含提示词预填充或一次性准备候选集。共享主机耗时会波动，合成基准不包含模型推理。

## 复现

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_prompt_batch.jl)检查多分词器调用次数、输入预检、动态和静态提示词混合及可变结果隔离。[独立压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter206_qwen3_prompt_batch/stress_prompt_batch.jl)比较整组与逐条调用的完整报告、解码步数及分支访问顺序。

本章的 118 项接口检查和 11,660 项压力检查在新的 Julia 进程中通过。另用 GPT-2、BF16、MoE 卸载和 Qwen3-VL 的 CPU 测试夹具核对预填充对象。未运行真实 GPU 或 Qwen3-VL-2B 权重验证。

在仓库根目录运行，只有最后一条命令需要 Qwen3-0.6B 的本地权重目录。

```sh
export OPENBLAS_NUM_THREADS=1
julia --project=. -O0 -t2 test/episodes/episode02*/chapter09*/test_prompt_batch.jl
julia --project=. test/episodes/episode10*/chapter206*/stress_prompt_batch.jl
julia --project=. benchmarks/hf_prompt_batch.jl
julia --project=. benchmarks/hf_prompt_batch.jl "$MODEL_DIR"
```
