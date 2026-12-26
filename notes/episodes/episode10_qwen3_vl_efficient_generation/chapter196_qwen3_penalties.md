# Chapter 196 — Qwen3 频次与出现惩罚、采样内存复用

[Episode 10](README.md) · [历史计数](../../../src/generation/hf_repetition.jl) · [采样实现](../../../src/generation/sampling.jl) · [批量测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter196_qwen3_penalties/test_qwen3_penalties.jl)

## 如何控制重复

如果希望模型少重复刚刚说过的话，可以只统计回答最近 64 个词元。

```julia
answer = generate_hf_text(bundle, prompt;
    strategy=:sample, temperature=0.8, top_k=40, top_p=0.95, min_p=0.1,
    presence_penalty=0.5, frequency_penalty=0.25,
    penalize_prompt=false, repetition_window=64, max_new_tokens=96)
```

对于历史中出现过的词元，`presence_penalty` 只减一次，`frequency_penalty` 每出现一次就多减一份。两者都接受 [−2, 2] 之间的实数，默认值为 0。负值会提高已出现词元的分数。需要重复人名、术语或代码标识符时，过大的正值可能干扰生成。

假设某词元原始分数为 4，已出现两次。先按[第 193 章](chapter193_qwen3_repetition.md)应用 `repetition_penalty=2`，得到 2。再减去 `0.5 + 0.25 × 2`，得 1。旧记录滑出窗口后，这个词元的分数会随剩余次数变化。

| 窗口内次数 | 乘除调整后 | 减去的分数 | 最终分数 |
|---:|---:|---:|---:|
| 2 | 2 | 1 | 1 |
| 1 | 2 | 0.75 | 1.25 |
| 0 | 4 | 0 | 4 |

贪心解码直接比较调整后的分数。采样随后应用温度、top-k、top-p 和 [min-p](chapter195_qwen3_min_p.md)。`top_logit` 记录调整后的最高分。`penalized_count` 是历史中的不同词元数。任一加法系数非零时，逐步记录同时包含两个系数。默认字段保持原样，`capture_logits` 和 [`model_logprob`](chapter194_qwen3_logprobs.md) 始终对应原始模型。

## 批量和部署

```julia
batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    strategy=:sample, top_k=40, presence_penalty=0.5, frequency_penalty=0.25,
    sampling_by_request=[nothing, (; frequency_penalty=0),
        (; strategy=:greedy, presence_penalty=0, frequency_penalty=0)])
```

上例第一列继承两个系数，第二列只保留出现惩罚，第三列关闭两项并切换到贪心。切换策略本身不会取消惩罚。每列独立记录历史，忽略填充。无效参数在模型计算、缓存重置和抽样前报错，零预算列同样会检查。

- 文本入口 `generate_hf_text`、`generate_hf_text!` 和 `generate_hf_qwen3_bf16!`，以及 Qwen3-VL 单条与批量的词元、聊天入口均可使用。
- `generate_hf_qwen3_bf16_xla!` 只允许 `:sample` 主机采样使用非零惩罚。XLA 主机采样保留显式 Float64 随机数，例如等概率二选一时，`prevfloat(0.5)` 选第一项，`0.5` 选第二项。旧版会把两个值都舍入成 Float32 的 0.5。`:device_sample` 仍使用 Float32。

## top-k 回退优化

[第 195 章](chapter195_qwen3_min_p.md)的小 k 实现会在分数先升后降时反复插入。现在先比较相隔 k 个位置的分数，用二分查找选一个宽度为 k 的窗口。任意 k 个分数中的最低分都不大于全局第 k 高分，因此可以安全地提高初始筛选门槛。即使输入没有明显峰值，也会检查所有剩余分数。插入次数用尽时只对已保留的 k 项和未扫描的部分做部分排序。同分项最终按原始词表顺序保留。

Zen 4 CPU，Julia 1.12.6，151,936 个 Float32 分数，原地筛选预热后取 51 次中位数。与上一版 `c32b643` 在同一进程内对照。

| 输入 | k | 上一版（μs） | 本版（μs） | 额外分配（字节） |
|---|---:|---:|---:|---:|
| 随机 | 40 | 113.13 | 112.20 | 0 → 0 |
| 先升后降 | 40 | 370.30 | 90.63 | 29,520 → 0 |
| 峰值偏向一侧 | 40 | 334.43 | 74.99 | 32,784 → 0 |
| 长平坦前缀后升高 | 40 | 420.77 | 203.82 | 33,168 → 3,768 |

共享主机的耗时有波动。这里测量的是筛选步骤，端到端速度还取决于模型前向、设备传输和解码。

## 采样缓冲区的生命周期

每次生成在第一次采样时分配分数和概率向量。后续步骤复用这两个向量以及排序所需的候选 ID 和分数。Qwen3-VL 批量生成按顺序处理各列，因此各列共用一份临时空间。历史计数与惩罚后的分数仍按会话保存。批量调用结束后不在模型或 K/V 缓存中保留采样工作区。

`capture_logits` 和 `capture_distribution` 返回独立副本。调用方修改某列某一步的结果，不会影响其他列或其他步骤。极低温度触发的 Float64 回退仍单独分配数组。未提供工作区的内部 `_sampling_distribution` 仍返回调用方独占的数组。

[采样分配量基准](../../../benchmarks/sampling_workspace.jl)在同一进程交替测量新建和复用两种方式，先验证分数和概率逐项一致，再取 51 次调用的中位数。使用 151,936 个 Float32 分数，温度 0.8、top-p 0.9、min-p 0.1。

| k | 每步新建（字节） | 预热后复用（字节） |
|---:|---:|---:|
| 1 | 1,215,664 | 80 |
| 40 | 1,235,752 | 464 |
| 256 | 1,273,944 | 36,040 |
| 151,936 | 3,647,120 | 608,208 |

数值表示计算一次分布时 Julia 累计分配的内存，不包含首次扩容、模型计算、设备传输或可选的记录副本。保留整个词表时，归并排序仍会产生临时分配。分配减少不保证每次调用的耗时都缩短。

## 复现

在仓库根目录运行。可将 [top-k 基准](../../../benchmarks/sampling_top_k.jl) 的最后一个参数省略以单测本版。最后一行需要本地 Qwen3-0.6B 权重。

```bash
git show c32b643:src/generation/sampling.jl > old_sampling.jl
julia --project=. benchmarks/sampling_top_k.jl old_sampling.jl
julia --project=. benchmarks/sampling_workspace.jl
julia --project=. test/test_sampling_core.jl
julia --project=. test/runtests_qwen3_vl.jl
OPENBLAS_NUM_THREADS=1 julia -O0 --project=. examples/qwen3_min_p.jl "$LIFEAI_QWEN3_MODEL_DIR" --penalties
```

## 真实权重核对

[示例](../../../examples/qwen3_min_p.jl)使用 CPU Float32 和 Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`。两次均输入「请用一句话描述春天的西湖。」，关闭思考模式，使用同一组 24 个随机数。温度为 0.8，top-k 为 40，top-p 为 0.95，min-p 为 0.1。

| 参数 | 回答末尾 | min-p 累计剔除候选数 |
|---|---|---:|
| 默认惩罚 | 涟漪，绿意盎然 | 59 |
| 出现惩罚 0.5，频次惩罚 0.25，窗口 32，计入提示词 | 涟漪，绿意与花 | 67 |

两次均达到 24 个词元的上限。「盎然」在两段回答前面的「生机盎然」中已出现。示例在每一步从原始分数与实际前缀重新计数，并用全排序和 Float64 概率核对候选、抽样及选中 ID。48 步结果都与独立计算一致，最大概率绝对误差小于 `4.49e-8`。这个例子展示了重复控制的效果，两段回答都可能被预算截断，无法据此推断回答质量。

## 验证范围

Julia 1.12.6 CPU 专项回归通过 15,481 项，含采样和文本生成 1,342 项、BF16 与 XLA 会话 1,006 项、Episode 09 和 10 共 13,133 项。最终优化后又复跑了第 196 章的 417 项，以及单独运行的 481 项采样核心测试，均通过，不重复计数。另用 4,050 组参数对照第 195 章的实现，覆盖有符号零、同分、极小温度和全词表排序，分数和概率均一致。

本轮未运行全仓测试。测试未配置文本模型的外部参考目录，真实 Qwen3-VL-2B 权重检测按配置跳过。视觉测试出现一条 Julia 1.12 关于 `PNGFiles.save` 的兼容性警告。未验证真实 CUDA 或编译后的 XLA 设备推理。
