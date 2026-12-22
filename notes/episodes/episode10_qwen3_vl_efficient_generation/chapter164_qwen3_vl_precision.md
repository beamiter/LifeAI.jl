# Chapter 164 — 双图 BF16 分叉与可选 Float32 视觉塔

[Episode 10](README.md) · 2026-12-22 Closed · [逐层误差、替换实验及混合精度验收](../../../benchmark_results/qwen3_vl_precision/summary.json)

## 第 38 步发生了什么

[第 161 章](chapter161_qwen3_vl_bf16_long.md)的双图输入有 164 个提示 token。沿用当时的 128 枚 Julia 输出作为固定前缀，对比 DSW 上的 Julia CUDA 与 CPU Transformers 4.57.0。两端先分别逐位复现各自保存的 128 组全词表 logits，再分析差异。

第 38 步的两个候选在 Julia 的 BF16 输出上都为 30.125，按原有顺序选择零基 ID 4707。把两端各自的最终隐藏状态与相同权重转为 Float64 重新做点积，得到以下结果。重算只用于诊断，不改变选词。

| 隐藏状态来源 | ID 4707 | ID 8706 | 较高者 |
| --- | ---: | ---: | ---: |
| Julia CUDA BF16 | 30.176318 | 30.164591 | 4707 |
| Transformers CPU BF16 | 30.294952 | 30.383359 | 8706 |

在最终舍入之前，两端的候选顺序已经不同。对 860,160 个处理后输入元素的比较未发现差异。最早测得的差异出现在视觉 patch 投影，573,440 个元素中有 10 个不同。把完全相同的参考输入送入视觉塔第一层的归一化和 QKV 投影，仍分别有 124 和 1,238 个元素不同。解码第 38 步，进入第一个文本块的向量相同，进入第二个文本块的 2,048 个值中已有 740 个不同。这里包含对历史 K/V 的注意力计算，不能仅凭首次差异就认定某一个算子是唯一原因。

## 逐项替换

[参考导出](../../../scripts/export_qwen3_vl_split_probe.py)记录视觉塔、主视觉合并、三路 DeepStack、28 个文本块输入和输出层前的隐藏状态。[重放脚本](../../../scripts/diagnose_qwen3_vl_bf16_split.jl)每次只替换表中列出的输入。分歧步号从 1 开始，均在相同前缀上比较。

| 送入 Julia 的参考数据 | 与 CPU BF16 首选不同的步号 | 平均绝对误差 |
| --- | --- | ---: |
| 无 | 38、121 | 0.083342 |
| 主视觉特征 | 38 | 0.074553 |
| 三路 DeepStack | 121 | 0.072352 |
| 主视觉与 DeepStack | 38 | 0.064267 |
| 每步最终隐藏状态，直接做词表投影 | 无 | 0.000000654 |

最后一组仍有 4,571 / 19,447,808 个输出值不同。第 121 步在 CPU BF16 下出现候选并列。上述替换不能保证另一条自由生成序列正确，也没有改动并列时的选择规则。

## 独立 Float32 对照

[CPU Float32 参考](../../../scripts/export_qwen3_vl_precision_reference.py)与[四种精度组合](../../../scripts/compare_qwen3_vl_precision.jl)使用相同模型、图像及前缀。各次运行均由 Julia 独立计算视觉特征，四组的 128 步首选均与 CPU Float32 一致，其中第 38 步为 4707。全 Float32 的 Julia 结果还与第 157 章原始贪心 logits 哈希一致。

| 视觉塔 | 文本解码器 | 相对 CPU Float32 的平均绝对误差 | 最大绝对误差 |
| --- | --- | ---: | ---: |
| BF16 | BF16 | 0.092746 | 0.908963 |
| BF16 | Float32 | 0.067634 | 0.934922 |
| Float32 | BF16 | 0.058974 | 0.787795 |
| Float32 | Float32 | 0.00000597 | 0.00007820 |

在这条双图输入上，只提升视觉塔精度使平均误差降低 36.4%。这个对照衡量接近 Float32 参考的程度，不衡量通用回答质量。BF16 跨后端的两处原有分歧仍然存在。

## 使用方式

```julia
using LifeAI, CUDA
using BFloat16s: BFloat16
v = load_hf_qwen3_vl_vision_parameters(model_dir; target_dtype=Float32, to_device=CUDA.cu)
t = load_hf_qwen3_vl_text_parameters(model_dir; target_dtype=BFloat16, to_device=CUDA.cu)
tokenizer = load_hf_qwen3_vl_tokenizer(model_dir)
out = generate_hf_qwen3_vl(v, t, tokenizer, messages;
    allow_fp32_vision=true, max_new_tokens=128, cache=:static)
```

批量接口 `generate_hf_qwen3_vl_batch` 支持相同选项。默认仍要求两塔同精度。显式开启后允许同一设备上的 Float32 视觉塔配合 BF16 文本权重。只在视觉合并后将主特征和三路 DeepStack 转为 BF16，文本权重和 K/V 均保持 BF16。视觉权重及视觉临时张量使用更多显存。

[高层接口验收](../../../scripts/verify_qwen3_vl_fp32_vision.jl)中，双图和 128 帧视频各生成 128 步，动态与复用静态缓存的逐步 logits 和有效 K/V 哈希相同。贪心 token 与原生 Julia BF16 均一致。另在三条 8 步合批请求上对比第 158 章的 CPU Float32 参考。图像、视频、混合输入的平均绝对误差分别从 0.09212、0.06292、0.06103 变为 0.07714、0.06225、0.05873。混合输入的最大绝对误差从 0.50703 升至 0.51534。两组的 24 枚贪心 token 都与 CPU Float32 相同。

## 复现

沿用 [第 157 章](chapter157_qwen3_vl_long_video.md) 的 `JL`、`M`、`OUT`。原始数据在 DSW 的 `/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-164-165.4VgF4Od1/`。两个诊断共用一次驻留加载，命令也可分进程执行。

```bash
R=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-157-158.ZZua96tX
W=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-161-162.eCVA1Vn6
P="$R/python/cpython-3.10-linux-x86_64-gnu/bin/python3"
export PYTHONPATH="$R/../qwen3vl-transformers-4.57.0/lib/python3.10/site-packages"
export PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
"$P" scripts/export_qwen3_vl_split_probe.py "$M" "$W" "$OUT/reference" --threads 6
"$P" scripts/export_qwen3_vl_precision_reference.py "$M" "$W" "$OUT/control" --threads 6
"${JL[@]}" scripts/diagnose_qwen3_vl_bf16_split.jl "$M" "$W" "$OUT/reference" "$OUT/split.json"
"${JL[@]}" scripts/compare_qwen3_vl_precision.jl "$M" "$W" "$OUT/control" "$OUT/precision.json"
"${JL[@]}" scripts/verify_qwen3_vl_fp32_vision.jl "$M" "$OUT/precision.json" "$R" "$W" "$OUT/mixed.json"
```
