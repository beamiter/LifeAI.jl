# Chapter 205 — 筛选前 K 个不同答案与单词元内存优化

[Episode 10](README.md) · [筛选实现](../../../src/generation/hf_top_continuations.jl) · [Qwen3 示例](../../../examples/qwen3_distinct_top.jl) · [CPU 基准](../../../benchmarks/hf_distinct_top.jl)

[第 204 章](chapter204_qwen3_candidate_reuse.md)的城市名列表里有两个“巴黎。”。如果要保留候选来源，两条记录都应该参与排名。如果要给用户两个不同的选项，就可以用 `distinct=true`。先选前两名再去重可能只剩一个答案，所以要在筛选前合并相同的词元序列。

## 从同一个提示词查询两种排名

以下示例使用已加载的 Qwen3-0.6B 模型包 `bundle`。

```julia
using LifeAI

labels = ["北京。", "东京。", "巴黎。", "巴黎。"]
answers = prepare_hf_candidates(bundle, labels)
messages = [(role="user", content="法国的首都是哪座城市？只输出城市名并加句号。")]
text = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
prompt = prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=answers.longest)

rows = top_hf_continuations(prompt, answers; k=2)
options = top_hf_continuations(prompt, answers; k=2, distinct=true)
@show rows.indices options.indices labels[options.indices]
```

使用 Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`、Float32 权重和 256 个位置的窗口，在 CPU 上分别运行动态与静态缓存。两种缓存的结果一致。四次对照中，去重筛选都解码了 2 步，完整打分需要 3 步。入选行的词元 ID 和逐词元对数概率与完整打分逐项相等。

| 排名方式 | 默认前两名 | 去重前两名 | 两个不同答案的分差 |
|---|---|---|---:|
| 对数概率总和 | 第 3、4 项，巴黎和巴黎 | 第 3、1 项，巴黎和北京 | 6.6480 |
| 逐词元均值 | 第 3、4 项，巴黎和巴黎 | 第 3、1 项，巴黎和北京 | 3.3240 |

## 输入与返回规则

- 默认按输入位置排名。开启去重后，字符串和手写 ID 只要编码结果相同，就共用第一次出现的位置。语义相近但编码不同的答案仍会分别参与排名。
- 使用总分 `ranking=:sum` 或逐词元均值 `ranking=:mean`，并列时优先返回原列表中靠前的答案。每个结果仍有独立的词元 ID 与对数概率数组。
- `k` 必须是正整数。四个输入只有三个不同的答案，去重时 `k=4` 会在解码前报错。所有输入都相同时可以取一个答案，分差决策仍需要两个不同答案。
- 只查询一次时，可以直接调用 `top_hf_continuations(bundle, text, labels; k=2, distinct=true)`。文本、视觉、BF16 和 MoE 卸载的预填充对象共用相同的筛选逻辑。

[第 203 章的分差决策](chapter203_qwen3_continuation_decisions.md)复用去重后的前两名，再检查分数是否有限、分差是否足够以及多个提示词的首选是否一致。需要处理并列或拒答时使用 `decide_hf_continuation`。只需陈列备选答案时，前 K 名即使同分也会按顺序返回。

## 单词元列表如何减少分配

单词元候选只需访问提示词末位的分布。旧实现为每个候选写入一项 Float64 分数，再筛选下标。新实现逐个读取候选，把分数和原位置配对，比较的是最终对数概率。两个不同的原始 logit 可能舍入为同一个分数，此时仍需遵守并列规则。

当 K 不超过 16 时，只保留有序的 K 项。更大的 K 使用最多 2K 个位置，缓冲区写满时用部分排序留下最好的 K 项。固定 K 后，筛选用的临时空间不随候选数增长。输入集合、提示词分布和返回结果各自占用空间。直接传原始列表仍要复制和处理全部输入，重复查询可用 `prepare_hf_candidates` 复用去重索引。

多词元候选继续使用[第 202 章的分支剪枝](chapter202_qwen3_top_continuations.md)。它们可以互为前缀。去重会改变入选门槛，搜索可能需要访问更多分支才能找到足够多的不同答案。

## 单词元候选的 CPU 对照

[合成基准](../../../benchmarks/hf_distinct_top.jl)把相同的单词元 ID 列表打乱，复用提示词末位分布与候选集，不做模型前向。对照组沿用第 204 章的完整分数数组。去重场景下，两组都读取候选集缓存的首次出现位置。脚本核对完整报告相等后，交替测量 31 轮。下表为第二次运行的单次累计分配量中位数，包含返回结果，不含预填充和候选准备。

| 输入条数 | 不同答案数 | 去重 | K | 完整分数数组（字节） | 逐项筛选（字节） |
|---:|---:|:---:|---:|---:|---:|
| 2,048 | 2,048 | 否 | 8 | 18,120 | 1,728 |
| 65,536 | 65,536 | 否 | 2 | 524,968 | 624 |
| 65,536 | 65,536 | 否 | 8 | 526,024 | 1,728 |
| 65,536 | 65,536 | 否 | 64 | 536,432 | 13,072 |
| 65,536 | 16,384 | 是 | 8 | 132,808 | 1,728 |

Julia 1.12.6、Zen 4 CPU、单线程 OpenBLAS 下，两轮分配量中位数一致。共享主机的耗时有波动。第二轮 65,536 条输入取前 8 名时，无重复组从 565.94 降到 383.91 微秒，每个答案重复四次的去重组从 86.27 增到 90.76 微秒。减少分配并不保证每种输入都更快。

## 核对与复现

[接口测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_distinct_top_continuations.jl)覆盖文本与 ID 混用、输入校验、结果隔离和动态与静态缓存。[随机树对照](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter205_qwen3_distinct_top/stress_distinct_top.jl)先给全部候选打分、稳定排序，再按顺序去重，对照下标与逐词元分数。[单词元专项](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter205_qwen3_distinct_top/stress_single_token_top.jl)覆盖正负零、并列和每次都替换入选项的递增分数。

第 199、202、203、204 和 205 章的七份独立压力测试共通过 124,200 项检查，其中本章 11,062 项。运行环境为 Julia 1.12.6，使用 `--compiled-modules=existing -Cnative,-avx512bf16`。

在仓库根目录执行，只有第一条 Julia 命令需要本地 Qwen3-0.6B 权重。最后三条命令使用第 204 章的原始实现对照默认行为。

```bash
export OPENBLAS_NUM_THREADS=1
julia --project=. examples/qwen3_distinct_top.jl "$MODEL_DIR"
julia --project=. benchmarks/hf_distinct_top.jl
julia --project=. test/episodes/episode10*/chapter205*/stress_distinct_top.jl
julia --project=. test/episodes/episode10*/chapter205*/stress_single_token_top.jl
baseline=$(mktemp)
git show 4a6321d:src/generation/hf_top_continuations.jl > "$baseline"
julia --project=. benchmarks/top_continuation_allocations.jl "$baseline"
```
