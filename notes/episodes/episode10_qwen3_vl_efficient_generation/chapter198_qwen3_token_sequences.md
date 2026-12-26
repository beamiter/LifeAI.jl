# Chapter 198 — Qwen3 多词元候选与稀疏采样

[Episode 10](README.md) · [前缀树](../../../src/generation/hf_token_sequences.jl) · [采样实现](../../../src/generation/sampling.jl) · [视觉批量测试](../../../test/episodes/episode10_qwen3_vl_efficient_generation/chapter198_qwen3_token_sequences/test_qwen3_token_sequences.jl)

## 从完整答案中选一个

假设三个商品编号分别是 `AB`、`ACD` 和 `XY`，每个字母对应一个词元。把所有字母传给[上一章的 `allowed_token_ids`](chapter197_qwen3_token_controls.md)也会放行 `AY`。用 `allowed_token_sequences` 指定三条完整路径，模型选择了 A 后就只能接 B 或 C，选择了 X 后只能接 Y。到达任一完整编号时生成自动结束。

实际分词可能把多个字母合并为一个词元。用模型自己的分词器对每个答案分别编码。

```julia
using LifeAI

labels = ["AB", "ACD", "XY"]
paths = [LifeAI.encode(bundle.tokenizer, s; add_special_tokens=false) for s in labels]
result = generate_hf_text(bundle, prompt; strategy=:greedy, cache=:static,
    allowed_token_sequences=paths, max_new_tokens=maximum(length, paths))
@assert result.stop_reason === :sequence
@assert result.generated_ids in paths
```

### 候选规则

- 输入是一个非空向量或元组，每项都是非空词元向量或元组。LifeAI 词表编号从 1 开始。所有候选合计最多 1,000,000 个 ID，重复输入也计入这个上限。
- 重复的路径只保留一次。一个完整候选不能同时是另一个候选的真前缀。例如要同时允许 `[a]` 和 `[a, b]`，可为两者追加同一个结束标记，改用 `[a, eos]` 与 `[a, b, eos]`。结束标记本身会占用一个词元的预算。
- 停止 ID 只能出现在序列末尾。正数 `max_new_tokens` 需要容纳最长候选。设置为零时仍校验路径，返回空结果和 `:length`。
- `allowed_token_ids` 与 `allowed_token_sequences` 二选一。可以继续使用 `logit_bias`、历史惩罚、温度、top-k、top-p 和 min-p。偏置无法让模型跳出当前分支。

### 如何理解概率

前缀树只记录不同的下一步 ID，按词表顺序排列。以开头的例子为例，如果所有分数相同，且没有过滤，第一步选择 A 和 X 的概率各为 1/2。最终 `AB`、`ACD` 和 `XY` 的概率分别为 1/4、1/4 和 1/2。重复输入 `AB` 不会改变分布。贪心策略在每一步比较当前分支的分数，不保证选到整条序列联合概率最高的候选。

`capture_distribution=true` 会在采样时记录保留下来的合法分支。只有一个分支时，其采样概率为 1。`top_logprobs` 和 `capture_logits` 仍记录原始全词表的信息，因此同一步的 `model_logprob` 可能远小于零。

### 停止与流式输出

正常到达叶子时返回 `:sequence`，即使恰好用完最后一个词元也是如此。流式输出会立即发送暂存在缓冲区的文本。EOS、匹配的停止字符串和回调的停止请求按原有优先级处理，可以提前中断或截短可见答案。调用方需要完整标签时，检查停止原因和原始 `generated_ids`。本接口只约束预先列出的有限序列。

## 视觉批量和部署

```julia
result = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats;
    max_new_tokens=8, allowed_token_sequences=paths,
    sampling_by_request=[nothing, (; strategy=:sample, top_k=2),
        (; allowed_token_sequences=nothing, allowed_token_ids=[a, b])])
```

上例假设三列的词元编号来自同一个视觉模型的分词器，且最长候选不超过 8 个词元。前两列共享候选树，各自维护生成进度。第三列显式关闭序列约束，改用固定词元集合。某列提前完成后，其他列继续生成。请求开始时会复制候选，回调中修改原始输入不影响已开始的请求。

`generate_hf_text`、`generate_hf_text!`、`generate_hf_qwen3_bf16!` 以及 Qwen3-VL 单条和批量的聊天、词元入口均可使用。XLA 会话仅支持编译为 `strategy=:sample` 的主机采样路径。

## 真实权重核对

[示例](../../../examples/qwen3_token_sequences.jl)使用 Qwen3-0.6B 修订版 `c1899de289a04d12100db370d81485cdf75e47ca`，在 CPU 上用 Float32 推理，关闭思考模式。三个候选分别是含有北京、东京和巴黎的完整 JSON 对象。

> 法国的首都是北京、东京还是巴黎？只输出含 city 字段的 JSON 对象。

动态缓存下的贪心生成和静态缓存下的固定抽样都得到 `{"city":"巴黎"}`。词元编号依次为 `[4914, 8927, 3253, 106005, 9208]`，在第 5 步以 `:sequence` 结束。示例逐步扫描原始候选列表，独立计算合法 ID、概率和采样结果，并用 JSON3 解析完成的文本。采样概率最大绝对误差约为 `8.28e-8`。一次答对不能说明通用问答准确率有所提高。

关闭新约束后，使用同一份权重、固定随机数、`top_k=40` 与 `min_p=0.1` 重放第 196 章的两组生成。默认设置和加入出现、频次惩罚的设置各运行 24 步，逐步用全排序参考结果复核。两组分别剔除 59 和 67 个候选，最大概率误差均为 `4.48e-8`。文本、步数、候选剔除数和最大误差的输出记录与 `fed7633` 逐字节一致。

## CPU 稀疏采样

当词表很大、top-k 很小时，绝大多数词元无需计算指数。新版复用概率缓冲区，每积累到 4k 个候选就用部分排序保留前 k 项。遇到大量持续升高的分数时限制候选更新次数，随后在已保留的分数和未扫描部分中确定截断值。

top-p 直接按词表顺序收集 top-k 的结果。候选数不超过词表长度的 1/8 时，CPU 向量路径仅为有限的候选分数计算指数，其余位置填零。求和与累积和仍保留全长数组，以维持 Float32 的归约顺序和概率阈值边界。

### 测量结果

[工作区基准](../../../benchmarks/sampling_workspace.jl)在同一个 Julia 1.12.6 进程中交替测量 `fed7633` 和新版。Zen 4 CPU，151,936 个正态分布的 Float32 分数，温度为 0.8，top-p 为 0.9，min-p 为 0.1。先确认分数和概率逐项一致，再对两边预热后的各 51 次测量取中位数。

| top-k | 旧版（μs） | 新版（μs） | 旧版分配（字节） | 新版分配（字节） |
|---:|---:|---:|---:|---:|
| 1 | 246.72 | 236.56 | 80 | 80 |
| 40 | 1,369.70 | 597.02 | 256 | 128 |
| 256 | 1,640.77 | 712.99 | 34,936 | 128 |
| 151,936 | 10,313.25 | 10,626.36 | 288 | 288 |

k 为 40 和 256 的分布计算耗时均下降约 56%。全词表路径没有进入稀疏分支，本次测量耗时增加约 3%。共享主机的 CPU 负载会影响计时。表中数据只覆盖单次采样分布的计算，不包含模型前向、设备传输、候选树构建或返回记录的副本。

### 验证范围

Julia 1.12.6 CPU 专项回归通过 16,441 项，其中采样、文本和部署会话共 2,702 项，Episode 09 和 10 共 13,739 项。完成稀疏采样与批量参数校验调整后，重新运行了前一组和第 197、198 章的 606 项视觉测试。重复运行不重复计数。

- 另外对照了 3,200 次分支选择。每次都从原始候选列表重新筛选符合已生成前缀的序列，核对合法下一步 ID、贪心选择或抽样结果以及到达叶子的时机。
- 默认优化和 `-O0` 各通过 562 项采样核心检查。两种模式各对照上一版 8,242 组输入，涵盖常用参数、极低温度、正负零、同分、单调序列、偏心峰值与随机分数。筛选分数、概率和同一随机数选出的 ID 均一致。另有 5,620 组单独的 top-k 对照通过。
- 未运行全仓测试。部署用例使用 CPU 小模型和 XLA 测试替身，未验证实体 CUDA 或编译后的 XLA 设备推理。文本外部参考目录未配置，真实 Qwen3-VL-2B 权重检查按配置跳过。视觉测试仍有一条来自图片依赖的 Julia 1.12 `PNGFiles.save` 兼容性警告。

## 复现

```bash
julia --project=. test/test_sampling_core.jl
julia --project=. test/runtests_qwen3_vl.jl
OPENBLAS_NUM_THREADS=1 julia -O0 --project=. examples/qwen3_token_sequences.jl "$LIFEAI_QWEN3_MODEL_DIR"
OPENBLAS_NUM_THREADS=1 julia -O0 --project=. examples/qwen3_min_p.jl "$LIFEAI_QWEN3_MODEL_DIR" --penalties

previous=$(mktemp)
git show fed7633:src/generation/sampling.jl > "$previous"
julia --project=. benchmarks/sampling_workspace.jl "$previous"
rm "$previous"
```
