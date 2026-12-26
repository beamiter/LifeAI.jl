# Chapter 192 — Qwen3 停止词与流式输出

[Episode 10](README.md) · [匹配和解码](../../../src/generation/qwen3_text_stream.jl) · [批量示例](../../../examples/qwen3_vl_mixed_batch.jl) · [回归测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter192_qwen3_stop_strings/test_qwen3_stop_strings.jl)

## 只输出第一段

如果只想要第一段文字，可以在回答中首次出现两个连续换行符时结束生成。假设 `session` 是已加载的 Qwen3 BF16 会话。

```julia
answer = generate_hf_text!(session, "分三段介绍杭州。";
    max_new_tokens=256, stop_strings=["\n\n", "\r\n\r\n"],
    on_text=piece -> (print(piece); flush(stdout)))
```

单个换行符也许是分隔符的开头。生成器会暂存这个换行符，直到下一个字符消除歧义。若接下来是普通文字，换行符和新文字一起送达。若第二个换行符到达，生成结束，两个换行符都不会发送。提示词中出现相同文字不影响回答。

`generate_hf_text`、`generate_hf_text!`、`generate_hf_qwen3_bf16!`、`generate_hf_qwen3_bf16_xla!`、`generate_hf_qwen3_vl`、`generate_hf_qwen3_vl_batch` 都支持 `stop_strings`。可以传一个字符串，或由字符串组成的向量或元组。空列表关闭匹配，空字符串和非法 UTF-8 会在生成前报错。即使没有设置 `on_text`，匹配也会生效。

## 批量聊天

沿用[第 190 章](chapter190_qwen3_vl_mixed_batch.md)的模型与两条会话。第一列遇到段落分隔符时停止，第二列遇到中文句号或问号时停止。

```julia
parts = [String[] for _ in chats]
result = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    max_new_tokens=[64, 128], cache=:static,
    stop_strings="\n\n", stop_strings_by_request=[nothing, ["。", "？"]],
    on_text=(column, piece) -> push!(parts[column], piece))
@assert join.(parts) == [row.completion for row in result.results]
```

`stop_strings_by_request` 与批次等长，包含零预算列。每项为 `nothing` 时沿用共享设置，传入字符串或列表时替换共享设置，传入 `String[]` 时关闭该列的匹配。各列独立结束，采样使用原来的随机数位置。

## 边界与返回值

- 匹配按字面进行，区分大小写，不执行正则表达式或 Unicode 归一化。先完成的停止词生效。如果多项在同一个位置结束，去掉其中最长的一项。例如回答为 `abcde`，停止词为 `["bc", "abc"]` 时可见回答为空。
- 匹配范围是按 `skip_special_tokens` 和 `decode_errors` 解码的新增文字。默认跳过的特殊词元不会打断匹配。替换模式可以匹配 `�`，严格模式会拒绝可见部分的非法字节。
- 命中时 `stop_reason` 为 `:stop_string`。同一步命中停止词元时 `:eos` 优先，其次为 `:stop_string`，最后为回调返回的 `:callback`。达到长度上限、遇到 EOS 或回调停止时，尚未匹配完整的前缀会补发。
- `completion` 和 `on_text` 都排除停止词及其在同一词元内的剩余文字。提供 `text` 的接口保留提示词加可见回答。`generated_ids`、`token_ids`、`on_token` 和采样记录保留整个命中词元。若要显示回答，请使用 `on_text`，直接解码 ID 会看到停止词。

每个停止词使用 KMP 前缀表。批量会话可以共享同一张表，各自记录已匹配的长度。每次只检查新增字节，最长的未完成前缀决定哪些文字还需要暂存。启用匹配的列会保留输出字节用于组装最终回答。

## 命令行与 HTTP

`run_qwen3_cuda_chat.jl`、`run_qwen3_xla_chat.jl` 和 `qwen3_xla_client.jl` 都接受可重复的 `--stop TEXT`。下面的 Bash 示例假定常驻服务已经启动，本地模型目录包含分词器文件。

```bash
julia --project=. scripts/qwen3_xla_client.jl "$LIFEAI_QWEN3_MODEL_DIR" \
  --prompt "列出杭州的三个景点，每行一个。" --stop $'\n' --stop "。"
```

XLA 服务的 `/api/generate` 接受 `options.stop` 字符串数组。下面的请求使用默认模型名和本机端口 11435。

```bash
curl -N http://127.0.0.1:11435/api/generate \
  -H 'Content-Type: application/json' \
  -d '{"model":"Qwen/Qwen3-8B","prompt":"从一数到十。","raw":true,"stream":true,"options":{"stop":["五"]}}'
```

命中后 `done_reason` 为 `"stop"`，`eval_count` 包括最后一个词元。设为 `stream=false` 可一次取得相同的可见回答。自定义生成器处理非空停止词数组时需接收 `stop_strings` 和 `on_text` 关键字，服务会关闭原始 ID 回调，避免它提前发送需要隐藏的文字。

## 复现

```bash
julia --project=. test/runtests_qwen3_vl.jl
julia --project=. examples/qwen3_vl_mixed_batch.jl "$LIFEAI_QWEN3_VL_2B_MODEL_DIR" --stop-strings
```

第一条命令包含按字符逐个检查的独立参考实现、小模型批量回放和静态缓存异常恢复测试。第二条命令使用本地 Qwen3-VL-2B-Instruct 权重，先得到完整回答，再复用静态缓存和相同采样矩阵，检查两列实际保留的采样记录及流式文本。

## 真实权重对照

Julia 1.12.6 在 CPU 上以 Float32 运行 `Qwen/Qwen3-VL-2B-Instruct`，权重修订版为 `78448d793a7eb2f7a987a1da76d464384aa1becd`。示例刻意在单词或句子中途停止，以检查终端能否隐藏整个分隔符。

| 问题 | 停止词 | 命中位置 | 可见回答 | 词元数 / 文本片段数 |
|---|---|---|---|---|
| 用英文回答方块颜色 | `ll` | 首个词元 `" yellow"` 的内部 | `" ye"` | 1 / 1 |
| 用中文描述图形、颜色和位置 | `正方形` | 第 6、7 个词元 `正` 和 `方形` | 图中是一个黄色的 | 7 / 5 |

两列都以 `:stop_string` 结束。文本片段拼接后与各自的 `completion` 相同，原始 ID 与[第 191 章](chapter191_qwen3_text_stream.md)对应回答的前缀一致。示例还逐项比对了本次运行的采样记录。XLA HTTP 测试使用模拟的预填充与解码函数，本次没有在 GPU 上执行。
