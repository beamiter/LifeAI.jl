# Chapter 195 — Qwen3 相对概率采样与 CPU top-k 优化

[Episode 10](README.md) · [采样实现](../../../src/generation/sampling.jl) · [真实权重示例](../../../examples/qwen3_min_p.jl) · [批量回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter195_qwen3_min_p/test_qwen3_min_p.jl)

## 何时使用 min-p

如果最高概率是 60%，`min_p=0.1` 会剔除概率低于 6% 的词元。如果最高概率只有 10%，门槛便降到 1%。同一个阈值允许模型在候选差距较小时保留更多选择。

```julia
answer = generate_hf_text(bundle, "春天的西湖";
    strategy=:sample, temperature=0.8, top_k=40, top_p=0.95,
    min_p=0.1, max_new_tokens=16, top_logprobs=3, capture_distribution=true)
for step in answer.trace
    println((step.step, step.candidate_count, step.sampled_probability, exp(step.model_logprob)))
end
```

[重复惩罚](chapter193_qwen3_repetition.md)和温度调整先改变分数，随后依次执行 top-k、top-p、min-p，最后重新归一化并抽样。`candidate_count` 和 `distribution` 记录最终候选。[原始模型对数概率](chapter194_qwen3_logprobs.md)仍按完整词表计算。

顺序会改变结果。例如三个候选的概率为 60%、30%、10%，取 `top_p=0.65`、`min_p=0.3`。top-p 保留前两项，两项都通过相对门槛，最终概率为 2/3 和 1/3。如果先去掉第三项再计算 top-p，第一项单独就够了。

## 入口和边界

- 默认 `min_p=nothing`，保持原有分布和记录字段。显式传入 0 也不筛选，但会在采样记录中写入 `min_p=0f0`。传入 1 时保留前两道筛选后所有并列第一的候选。
- 只接受有限的 [0, 1] 实数，拒绝布尔值和转成 Float32 后变为零的正数。贪心解码不接受显式阈值。
- `generate_hf_text`、`generate_hf_text!` 和 `generate_hf_qwen3_bf16!` 支持 `:sample`，或实际启用采样的 `:config`。参数按请求传入，原有模型配置文件格式不变。
- `generate_hf_qwen3_bf16_xla!` 仅在 `:sample` 主机采样时支持。此入口仍需指定 `top_logprobs` 才返回逐步记录。`:device_sample` 不支持此参数。
- Qwen3-VL 单条和批量的聊天、词元入口均支持。下例四列依次继承全局阈值、关闭筛选、提高门槛、切换至贪心。无效选项在视觉计算、缓存重置和抽样之前报错，包括零预算列。

```julia
batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    strategy=:sample, top_k=40, top_p=0.95, min_p=0.1,
    sampling_by_request=[nothing, (; min_p=nothing), (; min_p=0.3), (; strategy=:greedy)])
```

## CPU 实现

对调整后的分数 `s`，概率比值为 `exp(sᵢ - maximum(s))`。实现用 Float64 比较分数差与 `log(min_p)`，省去一次 softmax。启用 top-p 时只检查已经排好序的候选前缀。BF16 输入先按位扩展为 Float32，避免 Julia 1.12.6 在 x86 上以 `-O0` 读取标量时丢失次正规数。

当词表长度至少为 `8k²` 且分数和工作区均为普通向量时，top-k 在即将写入概率的缓冲区中维护 k 个分数。按词表顺序处理门槛处的同分项，正零和负零视作相等。插入次数达到预算时回退到原有的部分排序，避免有序输入导致大量搬移。

## top-k 基准

Julia 1.12.6，Zen 4，默认优化级别。用 `Xoshiro(505)` 生成 151,936 个 Float32 正态随机分数，另测一组先升后降的分数。每组先用全排序核对候选及其分数，然后取 51 次原地筛选的中位数。计时不含输入复制、softmax 或模型前向。

| 输入 | k | c2f1cf3（μs） | 本版（μs） | 每次额外分配（字节） |
|---|---:|---:|---:|---:|
| 随机 | 32 | 306.17 | 78.28 | 33,976 → 0 |
| 随机 | 40 | 509.13 | 177.82 | 33,976 → 0 |
| 随机 | 50 | 309.71 | 96.34 | 33,976 → 0 |
| 随机 | 256 | 319.25 | 322.40 | 34,680 → 34,680 |
| 先升后降 | 40 | 310.81 | 346.45 | 29,520 → 29,520 |

共享 CPU 上的耗时会波动。k=256 直接走部分排序。最后一组在插入预算耗尽后重新做部分排序，本次耗时增加约 11%。表中零分配只涵盖筛选步骤，采样仍需要完整词表大小的分数和概率缓冲区。

从仓库根目录运行以下命令。若本地没有旧提交，省略基准最后的文件参数可单测本版。

```bash
git show c2f1cf3:src/generation/sampling.jl > old_sampling.jl
julia --project=. benchmarks/sampling_top_k.jl old_sampling.jl
julia --project=. test/test_sampling_core.jl
julia --project=. test/runtests_qwen3_vl.jl
```

## Qwen3-0.6B 真实权重对照

在 CPU 上用 Julia 1.12.6 加载 `Qwen/Qwen3-0.6B` 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`，以 Float32、静态 K/V 缓存生成。输入为「请用一句话描述春天的西湖。」关闭思考模式，温度 0.8，top-k 40、top-p 0.95，使用 `Xoshiro(195)` 的同一组 24 个随机数。

| min_p | 生成词元数 | min-p 累计剔除候选数 | 候选概率最大绝对误差 |
|---|---:|---:|---:|
| 未传入 | 22 | 0 | 4.67 × 10⁻⁸ |
| 0.1 | 24 | 59 | 4.48 × 10⁻⁸ |

两次回答都从「春天的西湖是一幅生机盎然的画卷，湖面」开始，随后分别生成「波光粼粼」与「泛起柔和的涟漪」。第二次达到 24 词元预算。示例基于每一步的原始分数独立做全排序、Float64 概率归一化和按词表顺序抽样。46 步的候选 ID 与选中 ID 均一致。两次生成分叉后上下文不同，单个例子无法判断回答质量是否改善。

将本地模型目录作为唯一参数传入，目录中需包含 `model.safetensors`、`config.json`、`generation_config.json`、`tokenizer.json` 及 `tokenizer_config.json`。

```bash
OPENBLAS_NUM_THREADS=1 julia -O0 --project=. examples/qwen3_min_p.jl "$LIFEAI_QWEN3_MODEL_DIR"
```

## 回归范围

Julia 1.12.6 的 CPU 测试中，采样核心和第 8、9、19、20 章共通过 2,110 项。Episode 09 和 10 共通过 12,716 项，其中第 195 章占 255 项。最后将 min-p 筛选移到 top-p 排序前缀后，单独复跑第 195 章仍通过 255 项。测试未配置 Qwen3 官方参考目录和 Qwen3-VL-2B 权重，未验证 CUDA 或编译后的 XLA 设备推理。
