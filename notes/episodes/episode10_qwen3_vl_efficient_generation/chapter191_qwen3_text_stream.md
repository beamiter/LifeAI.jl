# Chapter 191 — Qwen3 流式文本与跨词元 UTF-8 解码

[Episode 10](README.md) · [增量解码](../../../src/generation/qwen3_text_stream.jl) · [混合批量示例](../../../examples/qwen3_vl_mixed_batch.jl) · [回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter191_qwen3_text_stream/test_qwen3_text_stream.jl)

## 让终端及时显示完整的字

「你」的 UTF-8 编码是三个字节 `E4 BD A0`。如果前一个词元带有 `41 E4`，后一个词元带有 `BD A0`，第一次回调就可以显示 `A`，第二次显示「你」。逐个词元单独解码会把这个字拆坏。等待整个缓冲区都合法才输出，又会延迟已经可以显示的 `A`。

现在可以通过 `on_text` 接收非空的 UTF-8 字符串。以已加载的 Qwen3 BF16 会话为例，终端每次收到一段就刷新一次。

```julia
function display_piece(piece)
    print(piece)
    flush(stdout)
    return nothing
end

result = generate_hf_text!(session, "用一句话介绍杭州。";
    max_new_tokens=64, on_text=display_piece)
```

| 入口 | 文本回调 | 词元回调的返回值 |
|---|---|---|
| `generate_hf_text`、`generate_hf_text!`、`generate_hf_qwen3_bf16!`、`generate_hf_qwen3_bf16_xla!` | `on_text(piece)` | 忽略 `on_token` 的返回值 |
| `generate_hf_qwen3_vl` | `on_text(piece)` | `on_token(id)` 返回 `:stop` 可停止生成 |
| `generate_hf_qwen3_vl_batch` | `on_text(column, piece)` | `on_token(column, id)` 返回 `:stop` 可停止当前列 |

所有这些接口都允许 `on_text` 返回 `:stop`。同一步先调用 `on_token`，再处理文本。停止时保留当前词元，结果标记为 `:callback`，遇到停止词元则优先标记为 `:eos`。只接受词元和位置的 Qwen3-VL 底层接口没有分词器，继续使用 `on_token`。

如果想在指定文字出现时停止，并从回答里隐藏它，可以使用[第 192 章的 `stop_strings`](chapter192_qwen3_stop_strings.md)。

## 批量生成

沿用[第 190 章](chapter190_qwen3_vl_mixed_batch.md)的模型和两条会话。第一列收到第一段可显示文字后结束。第二列继续生成，保留自己的 UTF-8 解码状态。

```julia
pieces = [String[] for _ in chats]
function receive_text(column, piece)
    push!(pieces[column], piece)
    return column == 1 ? :stop : nothing
end

batch = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    max_new_tokens=[4, 24], cache=:static, on_text=receive_text)
@assert join.(pieces) == [row.completion for row in batch.results]
```

- 每列最多暂存三个未完成的字节。每次只解码新词元和这些字节。片段边界按 Unicode 码点确定，组合字和多码点表情仍可能分段送达。
- 默认跳过特殊词元，零预算列不触发回调。Qwen3-VL 聊天可以设置 `skip_special_tokens=false` 输出特殊词元。遇到非法字节或生成结束时仍有残缺字符，默认按 `decode_errors=:replace` 输出替代字符 `�`，设置 `:strict` 则抛出 `ArgumentError`。
- 如果 `on_text` 返回 `:stop` 时当前词元末尾还带有部分字符，默认会再收到一段 `�`。这样，正常返回时拼接的文字始终等于 `completion`。回调次数可能与词元数不同。
- 回调同步执行。回调异常会中止本次生成。Qwen3-VL 静态缓存的逻辑长度归零，已发送的文字无法撤回。

## 复现

从仓库根目录运行下列命令。第一条运行视觉语言测试，第二条使用本地 Qwen3-VL-2B-Instruct 权重，在 CPU 上对照混合批量生成和静态缓存重放。输出 JSON 中每一行的 `fragments` 应当能拼回该行的 `completion`。

```bash
julia --project=. test/runtests_qwen3_vl.jl
julia --project=. examples/qwen3_vl_mixed_batch.jl "$LIFEAI_QWEN3_VL_2B_MODEL_DIR"
```

第 8 章用小模型检查全量重算、动态缓存和静态缓存三种模式。第 19–21 章分别检查 BF16 小模型、XLA 会话测试替身和 HTTP 服务的 NDJSON 输出。HTTP 流遇到坏字节时会发出替代字符，后续完整文字仍能继续送达。

## 实测结果

使用 Julia 1.12.6、CPU Float32 和本地 `Qwen/Qwen3-VL-2B-Instruct` 权重（修订版 `78448d793a7eb2f7a987a1da76d464384aa1becd`）。示例按第 190 章的设置，在第一列选出首个词元后停止，第二列按原采样矩阵继续。两列的词元 ID、回答和停止原因均与第 190 章一致。

| 策略 | 词元数 | 非空文本片段数 | 停止原因 | 拼接结果 |
|---|---:|---:|---|---|
| 贪心 | 1 | 1 | `:callback` | `" yellow"` |
| 采样 | 16 | 15 | `:eos` | 图中是一个黄色的正方形，位于深蓝色的背景中央。 |

采样列的最后一个词元是 EOS，默认不输出文本。该列的 16 步采样记录与同次运行中没有提前停止的基线完全一致。这次没有在 GPU 上运行。
