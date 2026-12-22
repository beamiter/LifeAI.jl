# Chapter 158 — Qwen3-VL 不等长图像与视频批量生成

[Episode 10](README.md) · 2026-12-22 Closed · [逐步比较报告](../../../benchmark_results/qwen3_vl_batch/summary.json)

## 接口和目标

一次把多个独立会话送入视觉塔和文本解码器。每条会话有自己的图像、视频、提示长度、三轴坐标和停止时刻。验收要求三条不同长度的请求能在同一组 K/V 张量内生成，改变 padding 内容不影响输出，某条提前结束不改变其他条的结果。Float32 还需要对照 Transformers 逐条运行的全词表 logits。

```julia
using LifeAI, CUDA

model = ENV["LIFEAI_QWEN3_VL_2B_MODEL_DIR"]
vision = load_hf_qwen3_vl_vision_parameters(model; target_dtype=Float32, to_device=CUDA.cu)
decoder = load_hf_qwen3_vl_text_parameters(model; target_dtype=Float32, to_device=CUDA.cu)
tokenizer = load_hf_qwen3_vl_tokenizer(model)
chats = [
    [(role="user", content=Any[
        (type="image", image="figure.png"), (type="text", text="图中是什么？")])],
    [(role="user", content=Any[
        (type="video", video="clip.mp4", max_frames=16),
        (type="text", text="描述物体的运动。")])],
]
batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats; max_new_tokens=32)
for row in batch.results
    println(row.completion)
end
```

[原始消息入口](../../../src/generation/qwen3_vl_generation.jl)复用单条处理器、模板与预算检查。视觉塔按会话顺序接收合并后的像素和网格，每个时空块内部独立计算注意力。主视觉特征和三组 DeepStack 特征按同样的顺序写回解码器。

[Token 入口](../../../src/generation/qwen3_vl_batch.jl)接收未填充的命名元组，每条包含 `input_ids`、`rope_layout`，可选 `vision_features` 和 `allow_video`。Julia 的 token ID 从 1 开始。左侧补齐至最长输入，解码时第一个新位置使用每条自身的有效输入长度加 `rope_delta`。注意力屏蔽填充值和未来位置。无效查询只访问自身，避免全屏蔽行产生非有限值。结束的行继续占用物理位置，但不会再追加有效 K/V 或输出。返回的 `attention_mask` 对应提示，`cache_mask` 对应实际缓存。

## 实测结果

DSW 的 RTX PRO 5000 72GB 使用官方 Qwen3-VL-2B-Instruct，Julia 1.12.6 与 CUDA.jl 6.2.1。对照组使用相同权重，在 CPU 上用 Transformers 4.57.0、PyTorch 2.7.1+cpu 的 eager 路径逐条运行。关闭 EOS，固定生成 8 步，共比较 24 个完整的 151,936 维向量。

| 会话 | 输入 token | 左侧补齐 | Float32 与 Transformers 的最大绝对误差 | 贪心 token |
| --- | ---: | ---: | ---: | ---: |
| 单图 | 86 | 40 | 5.436e-5 | 8/8 |
| 四帧视频 | 52 | 74 | 3.416e-5 | 8/8 |
| 图像与视频 | 126 | 0 | 4.626e-5 | 8/8 |

三个输入的 token ID 全部相同。所有步骤通过 Chapter 149 的最大误差、平均误差、相对 L2、余弦相似度和前两名间隔检查。28 层 K/V 形状为 `(128, 8, 133, 3)`。Float32 与 BF16 分别换序、替换 padding ID，逐步 logits 保持一致。将第一条的首个输出设为停止符后，三条分别输出 1、8、8 枚 token，结果与原序列的对应前缀一致。

两种精度分别与 Julia 单条运行相比，贪心 token 均一致。批量和单条之间的 logits 有数值差异，Float32 的最大绝对误差为 0.000129，BF16 为 0.78125。独立 Transformers 门禁仅覆盖 Float32。该实验验证固定输入的推理一致性，未评估开放式回答质量。

当前批量接口支持 greedy 和动态缓存。默认每条展开后的输入上限为 2,048 个 token，可用 `max_prefill_tokens` 指定。注意力存储随批量大小及补齐后长度的平方增长。预分配缓存复用与可重放采样仍走单条接口。

## 复现

DSW 系统的 Python 3.12 无法直接加载历史 Python 3.10 环境。本次在实验目录单独安装 Python 3.10.20，复用 Chapter 44 的依赖和 [Chapter 157](chapter157_qwen3_vl_long_video.md) 的 Julia 环境。原始张量与运行日志保存在 DSW 的 `/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-157-158.ZZua96tX/`。比较脚本会核对每个 logits 文件的 SHA-256，并从原始向量重算贪心决策。

```bash
R=/jfs/application/user/bgl/models/lifeai-oracles/qwen3vl-157-158.ZZua96tX
P="$R/python/cpython-3.10-linux-x86_64-gnu/bin/python3"
export PYTHONPATH="$R/../qwen3vl-transformers-4.57.0/lib/python3.10/site-packages"
export HF_HUB_OFFLINE=1 PYTHONDONTWRITEBYTECODE=1
"$P" scripts/export_qwen3_vl_batch_reference.py "$M" "$OUT/reference" --threads 6
for dtype in float32 bfloat16; do
  JULIA_CUDA_HARD_MEMORY_LIMIT=18GiB "${JL[@]}" scripts/verify_qwen3_vl_batch_cuda.jl \
    "$M" "$OUT/batch" "$dtype"
done
"$P" scripts/compare_qwen3_vl_batch.py "$OUT/reference" "$OUT/batch/float32"
```
