# Chapter 197 — Qwen3 词元限制、分数偏置与 CPU top-p 优化

[Episode 10](README.md) · [词元控制](../../../src/generation/hf_token_controls.jl) · [采样实现](../../../src/generation/sampling.jl) · [批量测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter197_qwen3_token_controls/test_qwen3_token_controls.jl)

## 让模型只回答 A、B 或 C

先用当前模型的分词器检查每个标签是否恰好占一个词元。下面的 `only` 会在标签需要多个词元时主动报错。

```julia
using LifeAI

labels = ("A", "B", "C")
ids = [only(LifeAI.encode(bundle.tokenizer, label; add_special_tokens=false))
       for label in labels]
answer = generate_hf_text(bundle, prompt; max_new_tokens=1,
    strategy=:greedy, allowed_token_ids=ids)
```

`allowed_token_ids` 接受非空向量或元组，使用从 1 开始的 LifeAI 词表编号。若手头是 Hugging Face 的编号，每个 ID 先加 1。重复项只算一次。同分和逆累积分布抽样都保留原有词表顺序，调换列表顺序不会改变结果。

限制在每个生成步骤都有效。如果允许回答提前结束，需要把 EOS 也列入允许集合。多词元标签之间可能发生交叉组合，因此限定词元集合不能保证整段输出符合某个语法。

## 调整候选分数

```julia
answer = generate_hf_text(bundle, prompt; max_new_tokens=1,
    strategy=:sample, allowed_token_ids=ids, logit_bias=Dict(ids[3] => 2),
    temperature=1, top_k=3, top_p=1, sample_uniforms=[0.5],
    top_logprobs=3, capture_distribution=true)
step = only(answer.trace)
```

`logit_bias` 接受词表 ID 到有限实数的字典，范围为 [−100, 100]。先应用[历史惩罚](chapter196_qwen3_penalties.md)，再加上偏置。贪心选择直接比较调整后的候选分数。采样继续应用温度、top-k、top-p 和 [min-p](chapter195_qwen3_min_p.md)。温度为 1 且没有后续过滤时，给 C 加 2 会把 C 相对于其他选项的概率比乘以约 7.39。加分无法让集合外的词元入选，有限负偏置也不能保证完全排除一个词元。

| 读取的字段 | 含义 |
|---|---|
| `step.token_id`、`step.second_token_id` | 实际选中的词元、调整后排名第二的词元。两者都使用原始词表编号 |
| `step.distribution`、`step.sampled_probability` | 保留下来的候选分布、所选词元在该分布中的概率 |
| `step.logits` | 传入 `capture_logits=true` 时记录的原始全词表分数 |
| `step.model_logprob`、`step.top_logprobs` | [原始模型概率](chapter194_qwen3_logprobs.md)的自然对数，覆盖整个词表，列表中可能出现被排除的词元 |

## 视觉批量与部署

```julia
batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    max_new_tokens=1, allowed_token_ids=ids, logit_bias=Dict(ids[3] => 2),
    sampling_by_request=[nothing, (; logit_bias=nothing),
        (; allowed_token_ids=[ids[1], ids[2]], strategy=:sample, top_k=2)])
```

上例假设三个聊天使用同一个视觉模型的分词器生成对应的 `ids`。第一列继承两个选项，第二列保留候选限制并关闭偏置，第三列只能在 A、B 中抽样。某列提供新字典时会整体替换共享字典。显式传入 `allowed_token_ids=nothing` 可恢复全词表。各列在视觉计算和缓存修改前先校验参数并复制设置，后续回调修改调用方的集合不会改变进行中的生成。

文本、BF16 会话、Qwen3-VL 单条与批量入口均支持这两个参数。XLA 只有以 `strategy=:sample` 编译的会话能在主机端应用它们，设备端策略会拒绝启用词元控制的请求。

## 真实权重对照

[三选一示例](../../../examples/qwen3_token_controls.jl)在 CPU 用 Float32 加载 Qwen3-0.6B，修订版为 `c1899de289a04d12100db370d81485cdf75e47ca`。关闭思考模式，使用静态缓存和一个词元的预算。

> 哪一个是行星？ A. 月球 B. 火星 C. 太阳。只输出 A、B 或 C。

贪心输出 A。给排名第二的 C 加 2 后，用 0.5 抽样得到 C。独立计算的概率如下。

| 选项 | LifeAI ID | 加分后的候选概率 |
|---|---:|---:|
| A | 33 | 0.47196946 |
| B | 34 | 0.00624131 |
| C | 35 | 0.52178922 |

示例从原始 logits 分别复算全词表对数概率和三个候选的归一化概率。候选概率的最大绝对误差为 `2.86e-8`，选中的 C 在原始全词表下的对数概率约为 −2.05054。正确答案是 B，两次输出都答错了。这个例子说明格式约束和事实准确性需要分开验证。

关闭两项新设置后，用同一份权重和固定随机数重放[第 196 章示例](../../../examples/qwen3_min_p.jl)的两组生成，每组 24 步。两次输出的文本、min-p 剔除候选数（59 和 67）及最大概率误差（均为 `4.48e-8`）与上一版记录逐字节一致。

## 分数精度与内存

- BF16 主机排名从存储位构造保持大小关系的整数键，保留正负零和子正规数的顺序。记录分数时从原始位扩宽到 Float32。Float16 分数先扩宽再计算差值，避免两个有限值的差在 Float16 中溢出。
- 部分长尾分布在 Julia 1.12.6 的 `-O0` 下会累积到 1.000003927 或 0.999995975。内部 softmax 结果只有在超出抽样器原有容差时才用 Float64 总量重新归一化。调用方传入的无效概率仍会报错。
- top-p 只对分数副本排序，找到截断分数后按原始顺序补足边界同分项。全词表路径无需排序 ID。稀疏路径保留 k 个候选的分数与编号，计算 softmax 和累积和时保留原来的零概率尾部，避免改变 Float32 的临界值。

## CPU 基准

用 Julia 1.12.6 在 Zen 4 上运行[对照基准](../../../benchmarks/sampling_workspace.jl)。两个版本使用相同的 151,936 个 Float32 随机分数，温度为 0.8，top-p 为 0.9，min-p 为 0.1。先核对两版返回的分数和概率，再预热并交替运行各 51 次，取中位数。

| top-k | 上一版 `140e1fb`（μs） | 本版（μs） | 上一版分配（字节） | 本版分配（字节） |
|---:|---:|---:|---:|---:|
| 1 | 269.32 | 301.20 | 80 | 80 |
| 40 | 1,546.81 | 1,506.62 | 464 | 256 |
| 256 | 1,605.87 | 1,556.26 | 36,040 | 34,936 |
| 151,936 | 14,518.95 | 10,295.55 | 608,208 | 288 |

全词表参与 top-p 时，这次测量的耗时下降约 29%。k 为 1 时直接返回单一候选，不进入 top-p，本次测量耗时略有增加。小 k 的计时随共享 CPU 负载波动。

表中分配量指复用工作区后每次计算分布时的增量。全词表场景每次新建工作区的对照为 2,431,456 字节。两种测量均不包含前向计算、设备传输或记录副本，不能直接推算每秒生成的词元数。

## 验证范围

Julia 1.12.6 CPU 专项回归通过 16,180 项。其中采样、文本与部署会话共 2,553 项，Episode 09 和 10 共 13,627 项。最后调整 BF16 排名和归一化后，重新运行了前一组与第 197 章的 494 项视觉测试。重复运行的测试只计一次。

- 与 `140e1fb` 对照 4,050 组参数，包括同分、有符号零、极低温度和全词表排序。使用相同的随机数，筛选后的分数、概率和抽中词元逐项一致。
- 使用四列交错请求，分别在 Float16、Float32、Float64 上检查贪心和抽样，共 5,760 次选择。默认优化和 `-O0` 均与独立计算一致。
- BF16 逐一检查全部 65,280 种有限数的排序键，再用 4,096 组三元输入对照前两名、分数差、原始分数及对数概率。
- 未运行全仓测试或真实 CUDA、编译后的 XLA 设备推理。部署测试使用 CPU 小模型和 XLA 测试替身。文本模型的外部参考数据未配置。真实 Qwen3-VL-2B 权重检查按配置跳过，视觉测试出现一条来自图片依赖的 Julia 1.12 `PNGFiles.save` 兼容性警告。

## 复现

```bash
julia --project=. test/test_sampling_core.jl
julia --project=. test/runtests_qwen3_vl.jl
OPENBLAS_NUM_THREADS=1 julia -O0 --project=. examples/qwen3_token_controls.jl "$LIFEAI_QWEN3_MODEL_DIR"
OPENBLAS_NUM_THREADS=1 julia -O0 --project=. examples/qwen3_min_p.jl "$LIFEAI_QWEN3_MODEL_DIR" --penalties

previous=$(mktemp)
git show 140e1fb:src/generation/sampling.jl > "$previous"
julia --project=. benchmarks/sampling_workspace.jl "$previous"
rm "$previous"
```
