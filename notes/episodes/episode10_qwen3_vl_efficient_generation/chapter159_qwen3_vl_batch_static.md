# Chapter 159 — Qwen3-VL 批量静态缓存与跨请求复用

[Episode 10](README.md) · 2026-12-22 Closed · [显存分配、输出摘要和逐次测量](../../../benchmark_results/qwen3_vl_batch_static/summary.json)

## 目标与接口

Chapter 158 的动态缓存每一步都要复制历史 K/V。本章要求不同长度的图像和视频请求共用一套固定存储，在切换批量大小后仍然匹配原动态路径。

```julia
cache = init_qwen3_vl_batch_static_kv_cache(decoder; capacity=512, batch_size=3)
first_batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    cache, max_new_tokens=32)
second_batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats[1:1];
    cache, max_new_tokens=16)
reset_qwen3_vl_static_kv_cache!(cache; clear=true)
```

这里的 `chats` 沿用 [Chapter 158](chapter158_qwen3_vl_batch.md) 的消息列表。使用 `cache=:static` 时，接口根据当前批量大小和最长提示自动分配。可用 `static_capacity` 指定每列的容量，再把返回的 `batch.cache` 传给下一批。传入已有对象时不再指定 `static_capacity`。默认仍使用动态缓存。

- 每列至少需要 `maximum(prompt_lengths) + max(0, max_new_tokens - 1)` 个位置。最后一个生成 token 不写回 K/V。
- `cache.batch_size` 是预留的列数，`active_batch_size` 是最近成功运行的批量大小。`position` 为包括左侧补齐在内的物理宽度，`cache_mask` 标记有效位置。
- `cache.layers` 保留完整物理存储。结果里的 `cache_layers` 借用当前前缀，复用前如需保留旧 K/V，请先复制。每个并发调用需要独立缓存。
- 预检在清空逻辑状态之前完成。超容量、列数超限、设备或精度不匹配、非法输入仍保留旧请求。执行期间如有异常，部分写入的前缀不会被标记为完整。零输出请求重置有效长度。显式 `clear=true` 会将所有预留列清零。

## 实测

[验证脚本](../../../scripts/verify_qwen3_vl_batch_static_cuda.jl)在 DSW 的 RTX PRO 5000 72GB 上加载官方 Qwen3-VL-2B-Instruct。每种精度只创建一套供复用的 28 层、56 块 K/V 存储，并另跑动态和每批新建静态缓存作为对照。三条聊天的输入长度为 86、52、126。复用时先跑三条、两条、一条，再回到三条。多列写入走完整切片，避免单列 CUDA 写入内核漏掉后续列。

两种精度在各自的三条缓存路径上均通过 8 步贪心、缩小批量、单列、提前停止、固定采样和 32 步满容量检查。每次比较逐步 logits、生成 ID、解码文本、完整采样记录、掩码和所有层的物理前缀 K/V 哈希。重用的 56 个缓冲对象与设备地址保持不变。输入 126 加 31 个新增位置刚好填满缓存。请求 33 个输出 token 或传入 NaN 抽样值均在改写旧数据前被拒绝。

| 精度 | K/V 常驻字节 | 动态累计分配 → 复用累计分配（字节） | 整批耗时中位数（秒） |
| --- | ---: | ---: | ---: |
| Float32 | 108,036,096 | 26,713,868,180 → 23,684,728,724 | 1.784 → 1.613 |
| BF16 | 54,018,048 | 14,374,689,468 → 12,860,119,740 | 2.442 → 2.181 |

每条请求生成 32 枚 token。两种模式各预热一次，随后交替顺序运行四对。计时包含媒体预处理、视觉塔、预填充、解码和选词，不含初次分配共享缓存。不同精度的进程和其他任务共用 GPU，耗时只描述本次试验。

`CUDA.@timed` 记录的是累计分配量。每对测量的分配差都等于 `2 × 28 × 128 × 8 × 3 × sum(127:157) × sizeof(dtype)`，对应省掉的 31 次 K/V 拼接。该数字不能直接换算为显存峰值。注意力临时数组仍有分配，已结束的列仍占用计算位置，选词仍将 logits 送回主机。

## 复现

在 [Chapter 157](chapter157_qwen3_vl_long_video.md) 的环境下设置 `M`、`OUT`、`JL`，每种精度使用独立 Julia 进程。原始材料位于 DSW 的 `/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-batch-159-160.wPL2dKDv/`。

```bash
for dtype in float32 bfloat16; do
  JULIA_CUDA_HARD_MEMORY_LIMIT=18GiB "${JL[@]}" scripts/verify_qwen3_vl_batch_static_cuda.jl \
    "$M" "$OUT/batch-static" "$dtype"
done
```
