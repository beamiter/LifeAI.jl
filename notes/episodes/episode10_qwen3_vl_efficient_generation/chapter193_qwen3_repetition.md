# Chapter 193 — Qwen3 重复惩罚与逐会话历史窗口

[Episode 10](README.md) · [历史记录与分数调整](../../../src/generation/hf_repetition.jl) · [批量对照示例](../../../examples/qwen3_vl_repetition.jl) · [回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter193_qwen3_repetition/test_qwen3_repetition.jl)

## 让模型少重复刚刚说过的内容

描述图片时，模型有时会反复使用同一个短语。可以在每次选择下一个词元前，调低近期出现过的词元的分数。例如，给已加载的 BF16 会话传入以下参数，只考虑本轮回答最近的 64 个词元。

```julia
answer = generate_hf_text!(session, "分别介绍三条西湖步行路线。";
    max_new_tokens=256, repetition_penalty=1.1,
    repetition_window=64, penalize_prompt=false)
println(answer.completion)
```

| 参数 | 默认值 | 作用 |
|---|---|---|
| `repetition_penalty` | `1` | 大于 1 降低重复词元的分数，介于 0 和 1 之间提高分数。1 关闭调整，沿用原有选词路径。 |
| `repetition_window` | `nothing` | 默认使用全部历史。正整数 N 表示只查看最近 N 个词元。 |
| `penalize_prompt` | `true` | 默认计入本次完整提示词。设为 `false` 时从回答的第一个词元开始记录。 |

提示词包含模板、历史对话、特殊词元和展开后的图像或视频占位符。批量左侧填充和 XLA 分块填充始终排除。只想减少回答中的重复，同时希望复用问题里的专有名词时，可以先尝试 `penalize_prompt=false`。

## 分数怎么算

历史为 `[1, 1, 2]`，当前模型分数为 `[4, -2, 3]`，系数为 2。词元 1 虽然出现两次，本步只处理一次。正分数除以 2，负分数乘以 2，得到 `[2, -4, 3]`。贪心解码会选词元 3。采样则在调整后再依次执行温度、top-k 和 top-p 筛选。

窗口长度按位置计数。若窗口为 3，加入词元 3 后历史变为 `[1, 2, 3]`，词元 1 仍在窗口里。实现通过环形缓冲区记录移出的 ID，用出现次数判断一个 ID 是否还有副本。新请求重新建立历史，即使复用同一个静态 K/V 缓存。

重复惩罚只影响候选分数，无法保证消除所有重复。过强的惩罚也会压低必要的标点、虚词或专有名词。需要严格控制结束位置时，可另用[第 192 章的停止词](chapter192_qwen3_stop_strings.md)。

## 批量控制

对于已准备好的两条 Qwen3-VL 会话，下面的例子让第一列使用全局设置，第二列切换到贪心解码，并把惩罚范围改为回答的最近 16 个词元。

```julia
batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    cache=:static, max_new_tokens=64, strategy=:sample,
    temperature=0.8, top_k=32, top_p=0.92, repetition_penalty=1.1,
    sampling_by_request=[nothing, (; strategy=:greedy,
        repetition_window=16, penalize_prompt=false)])
```

各列通过 `sampling_by_request` 覆盖任意一项。切换到贪心时仍继承全局重复惩罚，传入 `repetition_penalty=1` 可关闭该列的惩罚。每列只记录自己真实选出的词元，已停止或预算为零的列不会向其他列添加历史。无效参数在视觉计算、重置缓存和消耗随机数之前报错。

开启 `capture_logits=true` 时，`trace.logits` 保留模型原始分数。排名、分差和采样概率反映调整后的选词过程。启用惩罚时，每步还记录系数、窗口、是否计入提示词和 `penalized_count`，后者为本步选词前历史范围内的不同 ID 数量。

## 入口与复现

- `generate_hf_text`、`generate_hf_text!` 和 `generate_hf_qwen3_bf16!` 支持这三个参数。CUDA 聊天脚本对应 `--repetition-penalty`、`--repetition-window` 和 `--generated-only`。
- Qwen3-VL 单条和批量聊天、直接输入词元的两个入口均支持。模型的原始权重和分词器配置不变。
- `generate_hf_qwen3_bf16_xla!` 的 `:sample` 会话把分数返回主机，可以应用惩罚。`:greedy` 和 `:device_sample` 在设备上完成选词，非默认系数会报错。使用贪心模式的 XLA 常驻 HTTP 服务仍要求 `repeat_penalty=1`。

从仓库根目录运行以下命令。第二条需要本地 Qwen3-VL-2B-Instruct 权重和足够加载 Float32 模型的主机内存。

```bash
julia --project=. test/runtests_qwen3_vl.jl
julia --project=. examples/qwen3_vl_repetition.jl "$LIFEAI_QWEN3_VL_2B_MODEL_DIR"
```

示例先让两列使用相同的图片、中文问题和采样随机数，然后复用缓存重放，仅对第二列的回答启用 1.2 倍惩罚，窗口为 16。它核对第一列的完整记录，并从原始分数逐步重算第二列保留下来的候选分数。JSON 中的 `changed_steps` 表示至少一个保留候选的分数发生调整的步骤，不代表该步一定换了输出词元。

## 真实权重对照

使用 Julia 1.12.6 和 CPU Float32 加载 `Qwen/Qwen3-VL-2B-Instruct`，权重修订版为 `78448d793a7eb2f7a987a1da76d464384aa1becd`。两列都要求模型用一句中文说明图中物体的形状、颜色和位置。

| 设置 | 回答 | 生成词元数（含 EOS） |
|---|---|---:|
| 默认系数 1 | 图中是一个黄色的正方形，位于深蓝色的背景中央。 | 16 |
| 系数 1.2，仅统计回答的最近 16 个词元 | 图中是一个黄色的正方形，位于深蓝色背景中央。 | 15 |

两列前 11 个词元相同。对照列在第 12 步再次选中第 5 步出现的「的」（ID 9371），第二列在该步选中「背景」（ID 102194）。去掉这一个「的」后，两列的 ID 序列完全一致。对照列的完整记录与基线一致，第二列通过了全部 15 步候选分数检查。

这次 `changed_steps` 为空。它只统计经过 top-k 和 top-p 筛选后仍然保留、且分数改变的候选。调整分数也可能让词元退出候选集，因此需要结合实际输出 ID 判断选词变化。这里只展示一次固定输入的结果，无法从单个例子推断整体语言质量。XLA 测试使用模拟分数，本次未在 GPU 上运行。
