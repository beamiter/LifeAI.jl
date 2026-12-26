# Chapter 194 — Qwen3 逐词元对数概率与候选排名

[Episode 10](README.md) · [生成实现](../../../src/generation/hf_text_generation.jl) · [真实模型示例](../../../examples/qwen3_vl_logprobs.jl) · [回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter194_qwen3_logprobs/test_qwen3_logprobs.jl)

## 模型给选中词元多少概率

使用 `top_k=1` 时，采样器只剩一个候选，选中它的概率为 1。查看模型在完整词表上给它的概率，能看出这一步是否还有其他接近的候选。对已加载的文本模型，可以这样做。

```julia
answer = generate_hf_text(bundle, "杭州的西湖位于";
    strategy=:sample, top_k=1, max_new_tokens=8, top_logprobs=3)
for t in answer.trace
    println((t.step, t.token_id, exp(t.model_logprob), t.sampled_probability))
    for x in t.top_logprobs
        println((x.token_id, x.hf_token_id, exp(x.logprob)))
    end
end
```

| 参数 | 每一步的记录 |
|---|---|
| `top_logprobs=nothing`（默认） | 沿用现有字段，跳过概率计算和候选排序。 |
| `top_logprobs=0` | `model_logprob` 为选中词元的自然对数概率，`top_logprobs` 为空向量。 |
| `top_logprobs=N` | 额外记录模型原始分数最高的 N 个词元，N 不能超过词表大小。 |

候选按分数降序排列，同分时沿用词表顺序。`token_id` 从 1 开始，`hf_token_id` 从 0 开始。选中词元可能落在前 N 名之外，此时仍可读取它的 `model_logprob`。对数概率越接近 0，模型在当前上下文中分给这个词元的概率越高。这个值不能衡量整段回答的事实准确性。

## 原始分布与采样分布

假设三个词元的原始分数分别是 4、3、0，词元 1 已在历史中出现。应用[第 193 章的重复惩罚](chapter193_qwen3_repetition.md)，系数为 2，分数变成 2、3、0。此时 `top_k=1` 的采样会选词元 2，`sampled_probability` 为 1。原始模型给词元 2 的概率约为 0.265，`top_logprobs=1` 仍列出词元 1。

`model_logprob` 和候选的 `logprob` 都在重复惩罚、温度与 top-k/top-p 筛选之前计算。实现用 Float64 减去最大分数，把其中一个最大值的单位权重独立出来，通过 `log1p` 计算归一化项。这样可以保留极小的尾部概率，也能处理多个分数同时接近 Float32 上限的情况。

每一步只在记录中保留请求的候选。计算归一化项仍需遍历完整词表。[候选排序](../../../src/generation/stable_topk.jl)复用语义检索的算法，最多临时存放 2N 个索引。BF16 分数会先转换为 Float32。需要逐项复核时，可在文本或视觉生成接口另开 `capture_logits=true` 保留原始分数，采样路径还可用 `capture_distribution=true` 保留筛选后的分布。

## 批量请求与停止条件

以下三条会话依次保留前三名、只计算选中词元的概率、关闭概率记录。第一列和第三列采用贪心解码，第二列采样。

```julia
batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    top_logprobs=3, cache=:static, max_new_tokens=32,
    sampling_by_request=[nothing,
        (; strategy=:sample, temperature=0.8, top_k=32, top_logprobs=0),
        (; top_logprobs=nothing)])
```

一列直接填 `nothing` 表示继承全局设置。无效的候选数会在视觉计算、重置缓存和取随机数前报错，零预算列也会检查。每条记录对应一个实际生成的 ID，包括 EOS 和触发停止词的最后一个词元。停止词可以从可见文本中隐藏，生成 ID 与对应概率仍然保留。

## 入口与复现

- 文本生成支持 `generate_hf_text`、`generate_hf_text!` 和 `generate_hf_qwen3_bf16!`。
- Qwen3-VL 的单条和批量入口都支持，既可传入聊天消息，也可直接传入词元。
- `generate_hf_qwen3_bf16_xla!` 仅在 `:sample` 模式下将分数返回主机。该模式指定 `top_logprobs` 才会返回 `trace`。`:greedy` 和 `:device_sample` 只返回设备选出的 ID，指定候选数会报错。

从仓库根目录运行。第二条命令需要本地 Qwen3-VL-2B-Instruct 权重和能容纳 Float32 模型的主机内存。

```bash
julia --project=. test/runtests_qwen3_vl.jl
julia --project=. examples/qwen3_vl_logprobs.jl "$LIFEAI_QWEN3_VL_2B_MODEL_DIR"
```

示例先记录完整分数和筛选结果，再复用静态 K/V 缓存并开启前三名记录。它用完整词表的 softmax 和全排序逐步核对选中词元与前三名候选，检查两次的生成 ID、文本、停止原因和采样概率是否一致。

## 真实权重对照

在 CPU 上用 Julia 1.12.6、Float32 加载 `Qwen/Qwen3-VL-2B-Instruct`，权重修订版为 `78448d793a7eb2f7a987a1da76d464384aa1becd`。输入是一张深蓝底、中央有黄色正方形的图片。第一列用贪心解码回答英文颜色问题，得到 ` yellow`，原始概率约为 99.987%。另外两列用相同的中文问题和随机数生成描述，温度为 0.8，top-k 为 32，top-p 为 0.92。

两列中文回答的前 11 个词元相同，内容到「图中是一个黄色的正方形，位于深蓝色」为止。第 12 步的前三名如下。

| 候选 | Julia ID | 原始概率 | 无惩罚时保留 | 惩罚系数 1.2 时保留 |
|---|---:|---:|:---:|:---:|
| 的 | 9371 | 61.0535% | 是 | 否 |
| 背景 | 102194 | 38.9206% | 是 | 是 |
| 方形 | 113938 | 0.0080% | 否 | 否 |

第 5 步已经输出过「的」。对照列在第 12 步再次选中它，筛选后采样概率约为 63.71%。另一列只对回答最近 16 个词元应用 1.2 倍惩罚，「的」退出候选集，「背景」的采样概率变为 100%。这解释了第 193 章里 `changed_steps` 为空、回答却发生变化的现象。该字段只检查仍在候选集里的词元。

三列共生成 32 个词元，含两次 EOS。基线与重放的 ID、回答文本、停止原因和采样概率一致。选中词元和每步前三名共 128 个对数概率与完整词表重算结果的最大绝对误差约为 `2.84e-14`。这里验证的是一次固定输入的数值一致性，未测试 GPU 推理。
