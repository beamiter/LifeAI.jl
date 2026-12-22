# Chapter 157 — Qwen3-VL 长视频显存与 BF16 缓存一致性

[Episode 10](README.md) · 2026-12-22 Closed · [显存、输出哈希和逐次计时](../../../benchmark_results/qwen3_vl_long_video/summary.json)

## 验收范围

在 DSW 的 RTX PRO 5000 72GB 上加载 Qwen3-VL-2B-Instruct 的 625 个张量。将一个 256 帧、8 fps、96×128 的合成运动方块视频编码为 MP4。分别抽取 16 帧和 128 帧，再处理两张图像。这三次请求共享容量为 1,348 的预分配缓存。每条请求还用新建的动态缓存独立运行一次。固定生成长度并禁用 EOS，比较同一精度下的提示、生成 token、文本、每步全词表 logits 和最终有效 K/V 字节。

128 帧产生 64 个时间组，网格为 `[64, 6, 8]`，共 768 个视觉 token。展开后的提示长 1,341，生成 8 步只追加 7 个 K/V 位置，刚好填满缓存。额外请求第 9 步会在重置前被拒绝，旧的有效 K/V、位置和 mRoPE 偏移保持不变。接下来的双图请求使用相同的 56 块 K/V 存储，生成 128 步，最终有效长度为 291。

## BF16 第四步的差异

未修复的 `a8fcf21` 和仅优化视频路径的版本都未通过 128 帧 BF16 验收。两种缓存选出的 8 枚 token 相同，第 4 步 logits 最大绝对误差却达到 0.375。首个有差异的 K/V 位于第 10 层（从 1 开始）、位置 1,344。

独立注意力测试发现，在这台 GPU 上，长度从 1,024 变到 1,025 后多块归约开始出现差异。两条路径的分数和指数相同，Float32 分母的末位有差异，部分权重舍入到不同的 BF16 值。只复制到连续数组再调用两参数 `sum!` 仍能复现。CUDA 长序列分支现在用 `sum!(identity, dest, src)`，与动态路径的 `sum(exponents; dims=2)` 使用同样的归约初值。继续复用原来的指数缓冲，保留短序列融合内核。多块归约仍可能分配临时存储。

[CUDA 回归](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter157_qwen3_vl_long_video/test_qwen3_vl_frame_attention.jl)检查分母、最终注意力结果和缓冲指针，覆盖 1,023、1,024、1,025、1,342、1,344、1,348、2,048、4,097，再回到 1,024。修复后新进程真实模型的三组请求在 Float32、BF16 内均逐位一致。长视频实验只比较同精度下的缓存路径。独立 Transformers 对照见 [Chapter 158](chapter158_qwen3_vl_batch.md)。

## 资源开销

[视频解码](../../../src/data/hf_qwen3_vl_video_io.jl)按容器标注帧数预先选择索引，读取时复用一帧的 RGB 缓冲，只保留抽中的帧。实际帧数不同才按真实长度重读一次。每遍依然对所有解码帧执行总字节检查。默认抽帧上限仍为 32，要取 128 帧可在消息里传入 `(type="video", video=path, target_fps=4.0, max_frames=128)`。

[视觉注意力](../../../src/models/qwen3_vl_vision.jl)把相邻同尺寸时间组放进矩阵乘法的 batch 维，保持各组独立。按单个 Float32 分数张量 16 MiB 的目标分块，单个时间组超过该值时仍完整处理。此目标不涵盖 softmax 临时数组、解码器或整个进程。

在 16 帧上预热两种缓存路径，随后记录每组单次请求的 CUDA 内存池已用字节峰值，单位为 GiB。每条开始前做 GC、同步、回收并重置峰值计数器。两种缓存模式均含模型权重和常驻的共享缓存，不包含其他进程。绝对值受 GC 时机和 CUDA 内存池行为影响。

| 请求 | 输入 / 输出 token | Float32 动态 / 复用 | BF16 动态 / 复用 |
| --- | ---: | ---: | ---: |
| 16 帧 | 182 / 8 | 14.23 / 13.95 | 8.82 / 8.46 |
| 128 帧 | 1,341 / 8 | 24.07 / 24.05 | 24.01 / 28.80 |
| 双图 | 164 / 128 | 16.28 / 16.16 | 11.04 / 10.16 |

旧版 Float32 在 128 帧上的动态 / 复用峰值为 28.68 / 28.81 GiB。三组输入的全词表 logits 和有效 K/V 哈希与新版完全相同。旧版首次运行在打印完整 JSON 后写文件失败，基线直接取自日志中的完整 JSON。后续运行已修正写入逻辑。

BF16 的旧版无法通过长视频缓存检查，因此对照组在 `a8fcf21` 上仅应用 CUDA 求和修正。128 帧动态 / 复用峰值为 24.00 / 24.06 GiB。完整改动与这个对照的三组结果哈希相同，但复用路径的单次峰值上升至 28.80 GiB。不能由 Float32 的下降推断两种精度都节省显存。

把 `JULIA_CUDA_HARD_MEMORY_LIMIT` 从 32 GiB 降到 16 GiB 后，两种精度分别在独立进程中重跑三组请求。所有输出、逐步 logits 和有效 K/V 的哈希均与 32 GiB 时相同。128 帧时 Float32 的动态 / 复用池内峰值为 15.98 / 15.97 GiB，BF16 为 15.22 / 15.21 GiB。限额仅作用于 CUDA.jl 内存池，CUDA 上下文、驱动和其他分配仍需额外空间。不能据此断言 16 GiB 显卡足以运行。

在单独的合成注意力对照中，64 组各含 48 个 patch，16 个头，每头宽度 64。两种实现各预热一次，交替顺序测 10 对同步调用。Float32 的逐组 / 合并中位耗时为 26.40 / 3.59 ms，BF16 为 47.32 / 27.71 ms，各精度均 10 对全部缩短且输出相同。共享 GPU 上的这项测量只覆盖视觉注意力。

## 回归结果

本地全仓默认测试通过 40,304 项，2 项按配置跳过。最终 CUDA 修复在 DSW 上用真实权重复测，Episode 09 通过 1,890 项，Episode 10 通过 4,411 项，含长序列的 27 个新断言。两台机器的测试范围有重叠。

## 复现

原始日志、源码快照、独立参考及计数器报告位于 `/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-157-158.ZZua96tX/`。从 DSW 工作目录运行下列命令。两种精度各用独立进程。

```bash
cd /jfs/application/user/bgl/LifeAI.jl
export JULIA_DEPOT_PATH=/jfs/application/user/bgl/envs/lifeai/depot
export OPENBLAS_NUM_THREADS=1
M=/jfs/application/user/bgl/models/modelscope/Qwen/Qwen3-VL-2B-Instruct
OUT=$(mktemp -d ../models/lifeai-oracles/qwen3vl-repeat.XXXXXXXX)
JL=(/jfs/application/user/bgl/envs/lifeai/julia-1.12.6/bin/julia --startup-file=no
    --compiled-modules=existing --heap-size-hint=1600M -O1 --threads=1,0 --project=.)
for limit in 32GiB 16GiB; do
  for dtype in float32 bfloat16; do
    JULIA_CUDA_HARD_MEMORY_LIMIT="$limit" "${JL[@]}" scripts/verify_qwen3_vl_long_video_cuda.jl \
      "$M" "$OUT/$limit/$dtype" "$dtype"
  done
done
JULIA_CUDA_HARD_MEMORY_LIMIT=4GiB "${JL[@]}" scripts/benchmark_qwen3_vl_frame_attention.jl "$OUT/frame.json"
```
