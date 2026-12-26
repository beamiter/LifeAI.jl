# Chapter 199 — Qwen3 完整候选打分与共享前缀

[Episode 10](README.md) · [共享前缀实现](../../../src/generation/hf_continuations.jl) · [视觉入口](../../../src/generation/qwen3_vl_scoring.jl) · [真实权重示例](../../../examples/qwen3_continuation_scoring.jl)

## 为什么要给整条答案打分

假设词表中只有两个词元，模型在第一步给它们的概率分别为 0.49 和 0.51。选中词元 2 后，第二步两个词元的概率都为 0.5。要在 `[1]` 和 `[2, 1]` 中选一个，有三种常用规则。

| 规则 | 计算 | 首选 |
|---|---|---|
| [第 198 章的约束贪心生成](chapter198_qwen3_token_sequences.md) | 第一步 0.51 较大，之后只有 1 可选 | `[2, 1]` |
| `ranking=:sum` | 比较整条路径的概率 0.49 和 0.51 × 0.5 = 0.255 | `[1]` |
| `ranking=:mean` | 比较逐词元概率的几何平均值 0.49 和 √0.255 ≈ 0.505 | `[2, 1]` |

打分使用全词表上原始条件概率的自然对数，不应用温度、惩罚或候选过滤。总分是各步对数概率之和，均分是总分除以词元数。总分随路径延长只能降低或保持不变。若要区分“到这里结束”和“还可以继续”，请把结束词元也列入候选。分数未经候选间归一化，不能直接解释为答案正确的概率。

## 使用方法

以下代码假设已通过 `load_hf_qwen3_bundle` 加载 `bundle`。示例中的提示词已套用聊天模板。

```julia
using LifeAI

messages = [(role="user", content="法国的首都是北京、东京还是巴黎？只输出含 city 字段的 JSON 对象。")]
prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
labels = ["{\"city\":\"北京\"}", "{\"city\":\"东京\"}", "{\"city\":\"巴黎\"}"]
scored = score_hf_continuations(bundle, prompt, labels; cache=:static, ranking=:sum)
best = labels[scored.best_index]
for (label, row) in zip(labels, scored.results)
    println((; label, row.logprob, row.mean_logprob, row.token_logprobs))
end
```

| 入口 | 适用范围 |
|---|---|
| `score_hf_continuations(bundle, prompt, candidates)` | Qwen3 和 GPT-2 文本，默认 `cache=:dynamic`，也支持 `:static` |
| `score_hf_qwen3_vl(vision, decoder, tokenizer, messages, candidates)` | 单条含图像或视频的聊天请求，共用媒体特征和提示词 |
| `score_hf_qwen3_vl_tokens(decoder, input_ids, rope_layout, candidates)` | 已有词元和位置布局，候选使用 ID 序列，可传入 `vision_features` 和 `allow_video` |
| `score_hf_qwen3_bf16!(session, prompt, candidates)` | BF16 静态会话，成功后仅提示词仍在有效缓存中，可以继续解码 |

- 候选列表用非空向量或元组表示。每项是非空字符串或从 1 开始的词元 ID 序列，合计最多 1,000,000 个 ID。字符串单独编码，不追加空格、分隔符或 EOS。若答案需要前导空格，请显式写入。跨边界可能发生分词合并时，建议直接传入所需的词元序列。
- 结果保留 `prompt_ids`、`ranking`、`best_index`、`decode_steps` 和按输入顺序排列的 `results`。每项含 `token_ids`、`token_logprobs`、`logprob` 和 `mean_logprob`。候选允许重复，也可以是另一项的前缀。重复项的数组互相独立，最高分相同时选择最靠前的一项。
- 视觉入口使用动态缓存。BF16 会话在写入前校验参数，参数错误保留原会话，执行中出错则把逻辑位置重置为零。当前未提供 XLA 会话打分入口。

## 共享工作量

以 `[a]`、`[a,b]`、`[a,c,d]` 和重复的 `[a,b]` 为例。一次提示词预填充就能读出 a 的分数。解码 a 后从同一列读出 b 和 c 的分数，解码 c 后读出 d 的分数。此时 `decode_steps == 2`，恰好等于所有不同的非空真前缀数量。最长候选的最后一个词元只需打分，因此所需上下文容量为提示词长度加最长候选长度减一。

实现按词元序列的字典序排列下标，把共享前缀的候选分到连续区间。每次先给这一层所有分支打分，再用显式栈深度优先遍历。静态缓存回到父节点位置后可以覆盖后面的槽位。动态缓存先处理较小的分组，最后处理最大分组，进入最大分组前即可释放栈中的父状态。每次需要额外保留祖先时，子组的候选数量最多为父组的一半，因此同时保留的祖先状态数至多随候选数对数增长。每个状态本身的大小仍与上下文长度有关。

## 真实权重核对

使用官方 Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`，CPU Float32，关闭思考模式。对每个候选独立运行无缓存的完整前向计算，从提示词末尾起逐列计算参考对数概率。

| 完整答案 | 动态缓存总分 | 静态缓存总分 |
|---|---:|---:|
| `{"city":"北京"}` | −18.711325 | −18.711340 |
| `{"city":"东京"}` | −21.792994 | −21.793002 |
| `{"city":"巴黎"}` | −15.905162 | −15.905171 |

两种缓存和独立参考都选中巴黎。逐词元最大绝对误差约为 `1.68e-5`。每个候选有 5 个词元，逐个用缓存评分需要 3 次预填充和 12 次单步解码，共享后只需 1 次预填充和 6 次解码。这里统计的是解码次数，耗时还取决于模型、硬件和候选的分叉位置。

另用 4 个较长的 JSON 答案检查静态缓存。提示词为“法国的首都是哪座城市？只输出含 answer、country 和 city 的 JSON。”，其余聊天模板设置不变。候选名为北京、东京、巴黎、伦敦，格式为 `{"answer":{"country":"法国","city":"巴黎"}}`。4 项各有 11 个词元，共享前 9 个词元。逐项使用第 198 章的单路径约束和 `top_logprobs=0` 获取生成记录，44 个 `model_logprob` 与共享打分结果逐项完全一致。首选为巴黎，预填充次数从 4 次降至 1 次，解码次数从 40 次降至 13 次。

### BF16 会话与一个答错的例子

同一份 Qwen3-0.6B 权重还在 CPU 上做了 16 项 BF16 会话检查。以下请求用 31 个提示词元，5 个候选各有两个词元，包含重复答案和不同标点。打分只需 3 步解码。打分后直接追加首选答案的第一个词元，得到的下一步分数与重新预填充后追加同一词元完全相同。

```julia
using LifeAI

spec = qwen3_dense_spec(:qwen3_0_6b)
session = load_hf_qwen3_bf16_session(ENV["LIFEAI_QWEN3_MODEL_DIR"];
    variant=spec.variant, revision=spec.revision, context_tokens=64, prefill_chunk_tokens=32)
messages = [(role="user", content="法国的首都是北京、东京还是巴黎？只输出城市名并加句号。")]
prompt = apply_qwen3_chat_template(session.tokenizer, messages; enable_thinking=false)
labels = ["北京。", "东京。", "巴黎。", "巴黎！", "巴黎。"]
scored = score_hf_qwen3_bf16!(session, prompt, labels)
@assert scored.decode_steps == 3
@assert scored.results[3] == scored.results[5]
id = first(scored.results[scored.best_index].token_ids)
after = copy(decode_hf_qwen3_bf16!(session, id))
prefill_hf_qwen3_bf16!(session, scored.prompt_ids)
@assert after == decode_hf_qwen3_bf16!(session, id)
```

这次“北京。”得分 −3.9830，高于正确答案“巴黎。”的 −5.4103。模型给出了错误的首选。相比前面的 JSON 示例，提示词、输出格式和精度都变了，无法据此把差异归因于 BF16。复现实验时使用 Julia 1.12.6 和 `-O0 -Cnative,-avx512bf16`，沿用仓库在 x86 LLVM 18 上规避 BF16 向量转换问题的配置。

## 评测与生成概率

[概率计算](../../../src/generation/hf_logprobs.jl)由候选打分、生成记录和 [MMLU 评测](../../../src/eval/task_quality.jl)共用。先减去最大分数，留出一个最大值对应的单位质量，再以 Float64 累加剩余指数并调用 `log1p`。这样，两项极大分数并列时仍能得到 `−log(2)`，而接近 1 的概率也能保留很小的对数差。BF16 按位展开到 Float32，以保留次正规数。

当 MMLU 四个选项各占一个词元时，`:fast` 只归一化提示词的最后一列一次。使用 `:general` 时，仍对每个候选分别执行完整前向计算，保留原来的序列长度和精度行为。对每个候选只读取预测它的连续几列，普通 CPU 数组直接使用视图。两条路径在 BF16 下可能因归约顺序不同而产生不同分数，复核外部参考时应沿用原评测路径。

[CPU 基准](../../../benchmarks/qwen3_logprobs.jl)在同一进程中交替运行 `ffa350b` 和新版，各取预热后 51 次测量的中位数。环境为 Julia 1.12.6、Zen 4 CPU、151,936 个 Float32 分数。MMLU 测量包含分词和选项评分，用预生成的分数代替模型前向。生成记录测量仅覆盖所选词元和可选的前几名对数概率。共享主机负载会影响耗时，表中数字不能用于估计完整推理加速比。

| 操作 | 旧版（μs） | 新版（μs） | 旧版分配（字节） | 新版分配（字节） |
|---|---:|---:|---:|---:|
| MMLU 四选一 `:fast` | 8,115.72 | 669.79 | 6,094,912 | 17,040 |
| `top_logprobs=0` | 1,576.32 | 599.90 | 64 | 32 |
| `top_logprobs=3` | 1,727.83 | 768.73 | 208 | 208 |

额外检查覆盖 Float16、Float32、Float64 和 BF16，包含随机分数、单调分数、并列最大值和带符号的零。660 组输入生成的所选词元对数概率及排名记录与旧版逐项一致。

为检查 `:general` 的拷贝量，另用 121 个词元的提示词、四个各含两个词元的选项和预先生成的 `151936 × 123 × 1` Float32 数组。新旧四个分数在浮点容差内一致。预热后各测一次 `@allocated`，分配量从 308,775,312 字节降至 26,384 字节。该值只统计评分时新增的分配，不包含预先生成的数组，也不代表模型常驻内存。

## 验证范围

- 采样核心、文本、部署和评测的联合 CPU 回归通过 3,233 项。部署测试包含 XLA 会话的测试替身。
- [文本测试](../../../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_hf_continuations.jl)用独立完整前向核对两种缓存和两种排序方式，另覆盖不同分词边界、重复候选、上下文边界和长链。GPT-2 使用字节级 BPE 与可学习的绝对位置嵌入。
- Episode 09 和 10 完整复跑通过 13,825 项，按配置跳过 1 项真实视觉权重检查。其中第 199 章的 86 项[视觉测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter199_qwen3_continuation_scoring/test_qwen3_continuation_scoring.jl)覆盖 Float32 和 BF16 小模型。混合图像与视频的聊天请求只执行一次视觉特征提取。均匀分布下，长度 1 和 30 的候选按均分排名严格并列。
- [独立压力测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter199_qwen3_continuation_scoring/stress_shared_prefixes.jl)通过 10,860 项。固定随机种子生成 540 棵候选树，并检查 10 万层深链、1,000 路分支和 901 层连续分叉。每种树形在两种排序规则下分别模拟动态缓存和可覆写的静态缓存，逐项与独立的前缀概率表对照。这组额外检查未加入默认测试入口。

未运行全仓测试。未配置 GPT-2、Qwen3 文本及 MMLU 的外部参考数据，未用真实 Qwen3-VL-2B 权重、实体 CUDA 或编译后的 XLA 设备验证。Julia 1.12 下，视觉套件仍有一条来自图片依赖的 `PNGFiles.save` 兼容性警告。

## 复现

在仓库根目录运行以下命令。真实权重示例需要把 `LIFEAI_QWEN3_MODEL_DIR` 指向上述修订版的本地模型目录。其余命令可以离线运行。

```bash
export OPENBLAS_NUM_THREADS=1
julia -O0 --project=. examples/qwen3_continuation_scoring.jl "$LIFEAI_QWEN3_MODEL_DIR"
julia -O0 --project=. test/runtests_qwen3_vl.jl
julia -O0 --project=. test/episodes/episode10_qwen3_vl_efficient_generation/chapter199_qwen3_continuation_scoring/stress_shared_prefixes.jl

julia -O0 --project=. -e '
    using Test, Random, Lux
    import LifeAI
    @testset "Scoring" begin
        for file in ARGS
            include(abspath(file))
        end
    end
' test/test_sampling_core.jl \
    test/episodes/episode02*/chapter08*/test_qwen3_tokenizer_text_generation.jl \
    test/episodes/episode02*/chapter09*/test_qwen3_sampling_inference.jl \
    test/episodes/episode02*/chapter09*/test_hf_continuations.jl \
    test/episodes/episode03*/chapter10*/test_gpt2_hf_parity.jl \
    test/episodes/episode05*/chapter19*/test_qwen3_cuda_deployment.jl \
    test/episodes/episode05*/chapter20*/test_qwen3_xla_deployment.jl \
    test/episodes/episode07*/chapter37*/test_qwen3_task_quality.jl

previous=$(mktemp -d)
git archive ffa350b src | tar -x -C "$previous"
LIFEAI_BENCHMARK_MMLU_GENERAL=true julia --project=. benchmarks/qwen3_logprobs.jl "$previous/src"
```
