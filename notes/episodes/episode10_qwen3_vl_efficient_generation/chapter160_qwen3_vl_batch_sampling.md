# Chapter 160 — Qwen3-VL 批量采样、重放与独立 BF16 对照

[Episode 10](README.md) · 2026-12-22 Closed · [采样与参考结果](../../../benchmark_results/qwen3_vl_batch_static/summary.json)

## 复用缓存并重放

`generate_hf_qwen3_vl_batch` 和 `generate_hf_qwen3_vl_batch_tokens` 都可传入 `strategy=:sample`。同批使用相同的温度、top-k 和 top-p。每一列使用自己的抽样值。下面的示例沿用 [Chapter 158](chapter158_qwen3_vl_batch.md) 的模型与会话。

```julia
using Random
draws = rand(MersenneTwister(160), Float64, 8, length(chats))
opts = (; max_new_tokens=8, strategy=:sample, temperature=0.85f0,
        top_k=32, top_p=0.92f0, sample_uniforms=draws, capture_distribution=true)
a = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats; opts..., cache=:static)
b = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats; opts..., cache=a.cache)
@assert all(x.generated_ids == y.generated_ids for (x, y) in zip(a.results, b.results))
```

- 显式传入的矩阵形状为 `(max_new_tokens, batch_size)`。第 s 行第 b 列决定第 b 条请求第 s 步的选择，值域为 [0, 1)。矩阵不会消耗外部 RNG 的状态。对会话换序时同时换序矩阵的列。
- 使用 `rng` 时，每执行一步都按输入顺序为所有列取值，已经结束的列丢弃该步的值。这样同一个批次中的提前停止不会改变后续列使用的随机数。所有列结束后退出。
- `capture_distribution=true` 记录候选 ID、过滤后的 logits 与概率。Julia token ID 从 1 开始，`hf_token_ids` 和报告中的 ID 从 0 开始。若只需重放，保留抽样矩阵即可，无需保存全词表向量。

## 真实模型验收

在 RTX PRO 5000 72GB 上使用 [Chapter 159](chapter159_qwen3_vl_batch_static.md) 的三条会话和共享缓存。每种精度核对 24 次采样决策。独立参考对全词表稳定排序，计算 top-k 和累计概率截断，再按词表 ID 顺序重建逆 CDF。候选集合、选中 ID 与原始抽样阈值一致，候选概率最大绝对误差为 Float32 的 4.01e-8 和 BF16 的 4.50e-8。动态、新建静态和复用静态的输出、采样记录、逐步 logits 与 K/V 前缀一致。抽样序列与贪心序列不同。

独立的 Transformers 4.57.0 在 CPU 上使用 BF16 权重逐条执行两轮。第一轮自由贪心，第二轮用第 158 章 CUDA 的选择作为每一步的后续输入，保留强制选择前的全词表 logits。比较脚本验证原始权重、输入、条件序列和 logits 哈希。第 159 章重新生成的贪心结果与该 CUDA 基线逐步哈希一致。

| 输入 | 独立贪心 token 一致数 | 同前缀首选一致数 | BF16 最大绝对差 | 最低余弦相似度 |
| --- | ---: | ---: | ---: | ---: |
| 图像 | 8/8 | 8/8 | 0.75 | 0.99946 |
| 视频 | 8/8 | 8/8 | 0.71875 | 0.99902 |
| 图像和视频 | 8/8 | 8/8 | 0.6875 | 0.99935 |

这些 BF16 数字只描述三条短输入。Float32 参考继续使用原有的五项数值检查。BF16 的 logits 存在差异，不能据此推断更长的自由生成一致，也不能由重放一致性判断回答质量。

## 视频回答的错误案例

在 256 帧的合成 MP4 中，每帧只有一个黄色方块，水平及垂直方向都会折返。解码后逐帧比较绿色通道大于 150 的区域，全部 256 帧都与生成时的 20×20 方块位置吻合。示例用 16 帧视频与首帧图片合批提问，首帧回答正确，视频却被描述为两个方块。切换为单条 BF16 动态缓存，使用相同问题“用一句中文描述视频里物体的运动。”和 48-token 上限，得到以下贪心结果。

| 采样帧数 | 提示长度 | 模型回答 |
| ---: | ---: | --- |
| 16 | 183 | 两个黄色方块在深蓝色背景上上下移动。 |
| 32 | 349 | 两个黄色的方块在深蓝色的背景上不断移动。 |
| 64 | 680 | 一个黄色的方块在深蓝色的背景上缓慢地向右移动。 |
| 128 | 1342 | 一个黄色的方块在深蓝色的背景上缓慢地向右移动。 |

16 帧的单条和批量回答相同。增加至 64 或 128 帧后数量正确，但回答仍遗漏折返运动。此处只验证了一个合成视频，不能据此推断通用的最佳帧数。原始回答、采样索引和目标边界见 DSW 实验目录的 `demo.json` 和 `motion.json`。

本地默认全仓测试通过 42,180 项，另有 2 项按配置跳过。DSW 开启真实权重及 CUDA 后，Episode 09 通过 1,890 项，Episode 10 通过 6,291 项。两个环境有重复覆盖。

## DSW 复现

[中文视频示例](../../../examples/qwen3_vl_batch.jl)把 MP4 首帧和视频放入两个独立会话，依次执行贪心、采样和固定矩阵重放。使用 Chapter 157 的 `JL`、`M` 和 `OUT`。以下命令复用第 158 章归档中的解释器、模型输入和 CUDA 输出。

```bash
R=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-157-158.ZZua96tX
D=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-batch-159-160.wPL2dKDv
JULIA_CUDA_HARD_MEMORY_LIMIT=18GiB "${JL[@]}" examples/qwen3_vl_batch.jl "$M" "$D/square.mp4" 48

P="$R/python/cpython-3.10-linux-x86_64-gnu/bin/python3"
export PYTHONPATH="$R/../qwen3vl-transformers-4.57.0/lib/python3.10/site-packages"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
"$P" scripts/export_qwen3_vl_batch_reference.py "$M" "$OUT/bf16" --threads 6 \
  --dtype bfloat16 --teacher-forced-summary "$R/after/batch/bfloat16/summary.json"
"$P" scripts/compare_qwen3_vl_batch.py "$OUT/bf16" "$R/after/batch/bfloat16"
"$P" scripts/compare_qwen3_vl_batch.py "$R/reference" "$R/after/batch/float32"
```
