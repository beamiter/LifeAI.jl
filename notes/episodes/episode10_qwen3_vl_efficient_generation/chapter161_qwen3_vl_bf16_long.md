# Chapter 161 — Qwen3-VL 长生成的独立 BF16 对照

[Episode 10](README.md) · 2026-12-22 Closed · [逐步决策、误差和哈希](../../../benchmark_results/qwen3_vl_bf16_long/summary.json)

## 先区分两种问题

在 DSW 的 RTX PRO 5000 72GB 上运行 Julia 1.12.6、CUDA.jl 6.2.1 和官方 Qwen3-VL-2B-Instruct 权重。对双图和 128 帧视频各固定生成 128 枚 token，不因 EOS 截断。独立参考为 CPU Transformers 4.57.0 的 BF16 eager 路径。

1. 自由贪心检查两个后端能否从相同输入出发生成相同序列。第一次选择不同后，后续上下文已经改变，所以报告共同前缀长度。
2. 同前缀检查固定使用 Julia 的历史 token。Transformers 每一步先保存未修改的全词表 logits，再把指定 token 加到下一步输入中。由原始 logits 独立重算首选、分差和余弦相似度。每步比较 151,936 个值。

[Julia 导出](../../../scripts/verify_qwen3_vl_bf16_long.jl)验证模型、输入和第 157 章已有的前缀哈希。双图覆盖此前全部 128 步，视频覆盖此前的 8 步并扩展到 128 步。两组共用 1,468 个位置、56 块 K/V 存储，动态与显式复用静态路径的 token、逐步 logits、完整有效 K/V 哈希相同。

[Python 参考](../../../scripts/export_qwen3_vl_bf16_long.py)独立构造两幅原始图像。视频直接读本次解码的 RGB 和真实源帧索引，不再抽帧。双方独立执行处理器、模板展开和分词，输入 ID 必须相同。因此视频对照从 RGB 开始，不覆盖两套独立容器解码器。[比较脚本](../../../scripts/compare_qwen3_vl_bf16_long.py)拒绝权重、条件序列、原始张量哈希或决策不一致的记录。

## 结果

| 输入 | 提示 token | 最终位置 | 自由生成共同前缀 | 同前缀首选相同 | 最低余弦相似度 | 最大绝对差 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 双图 | 164 | 291 | 37/128 | 126/128 | 0.998404 | 1.0 |
| 128 帧视频 | 1,341 | 1,468 | 128/128 | 128/128 | 0.997351 | 2.5 |

双图第 38 步，CUDA 的两个候选分数并列，选择零基 ID 4707。CPU 参考偏好 8706，分差 0.125。继续以相同前缀测到第 121 步，CPU 的两个候选并列并选择 2168，CUDA 选择 9124，分差 0.125。保留了各自的选择规则。两次分歧均计入结果。

本章关闭的是独立对照工具和两组测量。BF16 跨后端的完整数值一致性仍未达到。Float32 门禁未调整。视频输出一致也不能说明物体数量和运动描述正确，后者见 [Chapter 162](chapter162_qwen3_vl_frame_pairs.md)。

## 复现

使用 [Chapter 157](chapter157_qwen3_vl_long_video.md) 的 `M`、`OUT` 和 `JL`，在 JFS 工作目录执行。原始权重、长序列张量和 MP4 不进 Git。

```bash
W=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-161-162.eCVA1Vn6
R=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-157-158.ZZua96tX
P="$R/python/cpython-3.10-linux-x86_64-gnu/bin/python3"
export PYTHONPATH="$R/../qwen3vl-transformers-4.57.0/lib/python3.10/site-packages"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
JULIA_CUDA_HARD_MEMORY_LIMIT=24GiB "${JL[@]}" scripts/verify_qwen3_vl_bf16_long.jl \
  "$M" "$W/square.mp4" "$OUT/cuda"
"$P" scripts/export_qwen3_vl_bf16_long.py "$M" "$OUT/cuda" "$OUT/reference" --threads 6
"$P" scripts/compare_qwen3_vl_bf16_long.py "$OUT/cuda" "$OUT/reference"
"$P" test/test_qwen3_vl_long_checks.py
```
