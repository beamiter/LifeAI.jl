# CPU 分词、采样和记忆检索的分配量对照

第一、二轮使用同一台 Sapphire Rapids 云主机，第三轮使用 Zen 4 云主机。前三轮均使用 Julia 1.12.6，默认优化级别，OpenBLAS 单线程。前三轮的两版使用相同的[基准脚本](../benchmarks/cpu_generation_memory.jl)、固定输入和仓库小型分词器。测量时分别加载两版相关源码，先预热，再取 9 次调用的中位数，日志加载取 5 次。表中单位为每次调用 Julia 累计分配的字节，不表示峰值内存或显存。共享主机的计时波动较大，表格只比较分配量。

## 第十五轮，过滤后抽样、复用记忆筛选与多档召回，以 `8c10622` 为基线

本轮在 Zen 4 云主机使用 Julia 1.12.6，Julia 与 OpenBLAS 各一个线程。先预热，再交替执行新旧版本。下面分别注明线程 CPU 时间、进程 CPU 时间和墙钟时间。分配量为 Julia 累计字节，计时不含模型前向。

### 过滤后只扫描候选

[采样器](../src/generation/sampling.jl)复用过滤时算出的概率总和。在稀疏 top-k 路径中，按词表顺序遍历已收集的候选 ID，跳过候选外的零概率。概率总和仍按完整向量的顺序归约，显式回放保留原有的 Float64 比较与补偿求和。[HF 简洁跟踪](../src/generation/hf_text_generation.jl)仍统计所有有限候选，包括因下溢而概率为零的词元。

| 151,936 个 Float32 分数，15 轮中位数 | 旧版线程 CPU μs | 新版线程 CPU μs | 每次分配字节 |
|---|---:|---:|---:|
| top_k=1，top_p=0.95 | 130.090 | 90.569 | 0 → 0 |
| top_k=40，top_p=0.95 | 738.334 | 613.961 | 128 → 256 |
| top_k=40，top_p=1 | 647.228 | 527.098 | 112 → 240 |
| top_k=256，top_p=0.95 | 769.085 | 657.734 | 128 → 256 |

每轮使用 8 个固定输入，温度 0.8，min_p=0.125，核对所有抽样结果和后续随机数。单候选沿用上一轮的直接选词路径，多候选在这组测量中每次多分配 128 字节。共享机器上的墙钟时间可能不同。

### 准备一次固定的记忆筛选

```julia
notes = AgentMemoryFilter(index; metadata_filter=(; source="notes"))
hits = retrieve_agent_memory(index, query; metadata_filter=notes, exclude_ids=seen)
```

[筛选快照](../src/agent/memory.jl)也能在构造时指定固定的 `exclude_ids`。检索时传入的名单只对本次请求生效。向量、文本、批量和上下文入口都可传入同一个快照。每次重新验证记录顺序、复制筛选掩码、计算分数、分组与多样性排序。快照保留原索引引用，原地编辑元数据不会更新成员。重建索引或增量刷新加入新记录后，应重新准备筛选。

以下在 4,096 条 64 维合成记录上按元数据选中一半，再排除前 1,024 个 ID，剩余 1,536 条，每个查询取 5 个结果。单位为整批墙钟毫秒，取 31 轮中位数。

| 查询 | 每次重新筛选 | 复用快照 | 单独准备一次 |
|---|---:|---:|---:|
| 单个查询 | 0.803 | 0.220 | 0.843 |
| 16 个查询 | 2.659 | 1.674 | 1.426 |
| 16 个查询，含分组和 MMR | 4.194 | 2.915 | 1.512 |

适合多次重复相同限制的检索。没有任何限制时，16 个查询直接执行为 1.381 ms，使用快照反而要 1.741 ms。

### 一次计算多档检索质量

[检索报告](../src/eval/memory_quality.jl)默认仍返回原有五个字段。使用 `agent_memory_retrieval_report(tasks, rows; cutoffs=(1, 3, 5))` 还能获得完整列表的 `mean_reciprocal_rank` 和按请求顺序排列的 `by_cutoff`。每档含 `k`、`recalled`、`recall_at_k` 与 `mean_reciprocal_rank`。截止值必须是互异正整数。

每项任务按首次命中的名次计分。第 3 名首次命中时，前 1 名贡献 0，前 3 名和前 5 名各贡献 1/3 的倒数排名。重复 ID 占用名次，漏检和空列表贡献零，全部任务都进入分母。任务和候选流均可单次迭代，命中后仍校验后续候选。

用 4,096 个任务、每个任务 128 个互异候选计算 1、3、5、10、20、50、100、128 八档。旧版按前缀调用 8 次，新版单次处理，11 轮进程 CPU 时间中位数从 69.978 降至 8.259 ms，分配从 17,594,112 降为 153,048 字节。默认单档从 22.540 降到 15.080 ms。输入是合成的排序结果，未计入检索耗时。

## 第十四轮，宿主端选词、记忆排除名单与配对检验，以 `8a154c0` 为基线

本轮使用 Julia 1.12.6 和 Zen 4 云主机，Julia 与 OpenBLAS 各一个线程。各项先预热，交替执行新旧实现后取中位数。共享 CPU 的计时会波动，下面只测对应环节。

### 大词表中只选一个词元

[宿主端选词](../src/generation/sampling.jl)对 Float32、Float64 步长向量分别检查有限性、求最大值、查找首个匹配位置。贪心遵循原精度的 `argmax`，最大值为零时保留正负零排序。正温度 `top_k=1` 先做缩放和屏蔽，按数值相等打平，保留一次随机抽样或显式回放。只选一个词元时可以省去整张概率向量。显式请求完整分布的接口仍然返回概率。

| 151,936 个 Float32 分数，11 轮 | 旧版 μs | 新版 μs | 概率向量数据，字节 |
|---|---:|---:|---:|
| 贪心 | 999.901 | 108.227 | 0 → 0 |
| 温度 0.8，top_k=1 | 372.055 | 127.359 | 607,744 → 0 |
| 温度 0.8，top_k=40 对照 | 700.373 | 661.651 | 607,744 → 607,744 |

每种词表复用 8 个固定输入，核对选中的 ID 和后续随机数。概率向量字节数不含分数缓冲区。选词耗时不含模型前向计算。

### 复用已校验的排除名单

[语义记忆检索](../src/agent/memory.jl)收到 `Set{String}` 类型的 `exclude_ids` 时仍逐一校验，只借用到本次筛选掩码建成。其他名单不超过 128 项时预留容量，长名单按不同 ID 数量增长，避免按重复次数分配空间。

| 4,096 条 64 维合成记录，16 个查询各取 5 条，15 轮 | 旧版字节 | 新版字节 |
|---|---:|---:|
| 无排除 | 59,624 | 59,624 |
| 80 个 ID，向量 | 63,648 | 61,608 |
| 80 个 ID，集合 | 63,648 | 60,232 |
| 1,024 个 ID，集合 | 109,976 | 60,232 |
| 4,096 个 ID 全排除，集合 | 199,072 | 1,760 |

这里计入 ID 校验、筛选、排名及命中快照的整批分配量。全排除时返回空结果。未据计时波动推断检索加速。

### 配对检验与学科报告

[配对比较](../src/eval/task_quality.jl)只索引基线 ID 和正误，按变体顺序一遍统计配对数量，允许变体是乱序子集。McNemar 双侧精确检验在下尾和中心补集之间选项数较少的一段，用整数递推相邻二项式系数。修复窄整数计数相加回绕及极小概率在翻倍前舍入为零的问题。超大样本仍有大整数计算成本。

| 统计任务 | 旧版 ms | 新版 ms | 分配字节 |
|---|---:|---:|---:|
| 10,000 条合成配对，失去 900、新增 1,000 | 18.277 | 3.089 | 10,306,112 → 222,464 |
| 10,000 条合成配对，失去 2,450、新增 2,550 | 126.854 | 1.905 | 41,122,832 → 301,128 |
| 第 37 章冻结的 200 题、8 科汇总 | 0.0435 | 0.0081 | 146,096 → 1,152 |

学科报告按科目单遍累计再按名称排序。表中分别取 11、7、11 轮中位数，未计模型推理和文件读取。

## 第十三轮，生成历史窗口、排除已读记录和审核预算，以 `f0c5bfd` 为基线

### 只调整最近出现的词元

[普通生成](../src/generation/text_generation.jl)和[缓存生成](../src/generation/kv_cache.jl)均可设置以下参数。文本和 ID 入口、动态和静态 KV 缓存使用相同规则。

| 参数 | 默认值 | 作用 |
|---|---|---|
| `presence_penalty` | 0 | 只要某 ID 出现在历史中，就从它的分数减去该值一次 |
| `frequency_penalty` | 0 | 从分数再减去该值乘以 ID 在历史中的出现次数 |
| `repetition_window` | `nothing` | 传入正整数 N 时，仅计入最近 N 个 ID，重复出现也占窗口位置 |
| `penalize_prompt` | `true` | 设为 `false` 时只统计新生成的 ID |

两项加性惩罚都接受区间 [-2, 2] 的有限实数，非零值转为 Float32 后须仍非零。正值抑制重复，负值鼓励重复。例如设置 `penalize_prompt=false, repetition_window=32, presence_penalty=0.5, frequency_penalty=0.2`，最近 32 个新生成的 ID 中出现 3 次的词元扣 1.1 分。先应用上一轮的 `repetition_penalty`，再扣分，最后执行贪心选择或温度和采样过滤。最短长度对显式停止 ID 的限制仍优先。

1,500 项旧版兼容检查、4,500 项逐步重算历史的独立检查、480 项小型 GPT 对照及两项缓冲复用检查通过。未测量自然语言生成质量。

### 下一轮检索排除已经读过的记录

[语义记忆](../src/agent/memory.jl)的向量、文本、批量检索和上下文入口支持 `exclude_ids`。传入有效日志 ID 的向量、元组或集合，同批所有查询共享。重复 ID 和索引中不存在的合法 ID 不影响结果。省略或传空集合时保留原行为。筛选在分组、MMR 候选选择及上下文预算前完成，排除的记录不占名额。

```julia
first_hits = retrieve_agent_memory(index, query_embedding; top_k=5)
next_hits = retrieve_agent_memory(index, query_embedding;
    top_k=5, exclude_ids=[hit.id for hit in first_hits])
```

对 4,096 条 64 维合成记忆进行 16 个查询，每次取 5 条。第二轮一起排除第一轮命中的 80 个 ID，仍填满 80 个位置，两轮之间重复为零。预热后交替运行 15 轮，整批中位耗时从 2.580 ms 增到 4.639 ms，累计分配从 59,624 增到 63,648 字节。排除集合的校验和掩码构建计入其中。9,917 项独立检查覆盖完整排序、分组限额、MMR、同分及稀疏过滤。

### 减少反推审核预算时的大整数计算

[置信界计算](../src/eval/continuation_statistics.jl)在二分查找中只需要判断二项尾概率是否达到要求。对于原先进入精确分支、观测数至多 4,096 且概率的二进制分母不超过 2^64 的情况，从众数向两侧递推，以整数上下界判断。界限无法确定答案时继续原来的精确求和。对外返回的概率仍沿用原算法。

| 输入 | 交替轮数 | 基线耗时 | 本轮耗时 | 基线分配字节 | 本轮分配字节 |
|---|---:|---:|---:|---:|---:|
| 2,000 题，先导展示 500/1,000 | 11 | 29.789 ms | 0.513 ms | 10,524,448 | 92,544 |
| 4,096 题，默认展示率 | 7 | 70.647 ms | 0.281 ms | 13,635,416 | 36,176 |
| 100 万题，默认展示率 | 21 | 0.070 ms | 0.069 ms | 109,984 | 109,984 |

首行对应 `continuation_shortlist_budget(2000, 500, 1000)`，累计分配减少 99.1%。独立核验包括 4,100 项整数递推、6,314 项临界概率及相邻浮点数对照、736 项旧版返回值和类型对照。所有表格都采用 Zen 4、Julia 1.12.6、Julia 和 OpenBLAS 各一线程，取同进程预热后交替测量的中位数。共享 CPU 的耗时会波动。

## 第十二轮，生成重复惩罚、分组检索和密集覆盖率，以 `298d315` 为基线

### 对已出现的词元调分

[普通生成](../src/generation/text_generation.jl)和[缓存生成](../src/generation/kv_cache.jl)均可使用 `repetition_penalty`。传入有限正数，默认 1 关闭。大于 1 抑制重复，介于 0 和 1 之间鼓励重复。启用时使用 Float32，对完整提示和已生成历史中的每个不同 ID 每步只调整一次。即使某个 ID 已经滑出模型的输入窗口，仍会参与调整。

例如原始分数为 `[8, 6, 5, 1]`，提示为 `[1, 1]`。设置 `repetition_penalty=2`，ID 1 的分数从 8 降为 4，贪心选择 ID 2。负分则乘以惩罚系数。调分先于温度、`top_k`、`top_p` 和 `min_p`。被 `min_new_tokens` 暂时屏蔽的 ID 不参与调分，原始分数仍须通过校验。

[生成测试](../test/episodes/episode01_transformer_and_training_foundations/chapter02_gpt_xla_kv_cache/test_kv_cache.jl)覆盖普通、动态和静态缓存以及文本回调。另做 1,500 项默认行为对照、3,000 项独立逐 ID 调分对照和 288 项小型 GPT 完整前缀重算对照。这些检查只验证实现，未评估自然语言输出质量。

### 小候选池直接选取同组限额内的记录

[语义记忆](../src/agent/memory.jl)在候选池最多 32 条且元数据过滤没有排除绝大多数记录时，按查询维护一个稳定有序的候选列表。某组满额后，新记录只有胜过本组最弱的命中才能替换它。同分优先保留日志中更早的记录。更大的候选池及稀疏过滤继续用分组部分排序。启用 MMR 时按重排前的候选池大小选择算法。

沿用上一轮 4,096 条、64 维合成记忆，16 个查询各取 5 条。同进程预热后交替运行 15 轮，按整批查询取中位数。MMR 的候选池为 20，权重 0.5。

| 方式 | 基线耗时 | 本轮耗时 | 基线分配字节 | 本轮分配字节 |
|---|---:|---:|---:|---:|
| 无分组限额 | 1.260 ms | 1.244 ms | 59,624 | 59,624 |
| 每个主题一条 | 4.470 ms | 2.093 ms | 383,936 | 93,920 |
| 每个主题一条并启用 MMR | 4.076 ms | 3.300 ms | 384,528 | 95,696 |

每个主题一条时，分配减少 75.5%，平均覆盖仍为 5 个主题，平均查询余弦仍为 0.468。8,763 项独立对照覆盖了缺失元数据、分组数量、同分、评分阈值与 MMR。限额仍会改变入选结果与平均相关性。

### 减少密集覆盖率评估的临时存储

[覆盖率曲线](../src/eval/continuation_curve.jl)把每个候选的组序号、首次入选的校准秩和题号编码到一个 UInt64 中。每个字段占 20 位，在当前 100 万题上限内可容纳所有序号。候选分数完成最后一次读取后，复用本次计算私有的缓冲区存放排序数据。外部传入的组标签仍可用完整的 Int 范围。默认七档沿用原算法。

200 道固定 MMLU 评分题按题号分为 5 组，预热后交替运行 21 轮。8,192 道合成题分为 16 组，每题 4 个不同候选及一个重复项，测量 13 轮。表中为进程 CPU 耗时和累计分配中位数，不含模型前向。

| 样本和档数 | 基线 CPU | 本轮 CPU | 基线分配字节 | 本轮分配字节 |
|---|---:|---:|---:|---:|
| 固定题，默认七档 | 0.115 ms | 0.115 ms | 23,976 | 23,976 |
| 固定题，500 档 | 0.171 ms | 0.148 ms | 112,320 | 98,808 |
| 合成题，25 档 | 10.097 ms | 10.875 ms | 1,276,256 | 750,368 |
| 合成题，100 档 | 9.517 ms | 9.211 ms | 1,296,224 | 770,336 |
| 合成题，500 档 | 11.852 ms | 11.155 ms | 1,401,776 | 875,888 |

合成题 100 档分配减少 40.6%，25 档的 CPU 耗时增加约 7.7%。31,500 项旧版对照、212 项独立逐组校准检查和 603 项百万题边界检查均通过。本轮使用 Zen 4、Julia 1.12.6、Julia 和 OpenBLAS 各一线程，共享主机上的计时会波动。

## 第十一轮，推迟停止词元、限制同组记忆和加速多档覆盖率评估，以 `a1c4b54` 为基线

### 推迟显式停止 ID 的首次出现

通用 `generate` 和 `generate_cached` 支持 `min_new_tokens=m`，默认 0，取值为 `0:max_new_tokens` 内的整数。前 `m` 次采样在贪心选择和所有采样过滤之前排除 `stop_token_ids`，第 `m + 1` 次才允许选中这些 ID。若 `m > 0` 且停止 ID 覆盖整个词表，请求会报错。

只有显式指定的停止 ID 受限。若希望推迟 EOS，需要把它加入 `stop_token_ids`。停止序列、停止字符串和回调仍可提前结束生成。设置 `min_new_tokens=2` 的测试中，回调依次收到两个 `A` 和一个隐藏的 EOS，`generated_tokens` 为 3，可见新增文本为 `AA`。

与先删去禁用 ID 再从剩余词表采样的独立实现对照，4,000 组随机用例的采样 ID 和后续随机数一致。使用小型 GPT 和固定输出模型的 147 项检查覆盖普通生成及动态、静态 KV 缓存。

### 按元数据限制每组记忆的条数

`retrieve_agent_memory`、`search_agent_memory` 及其上下文接口可成对传入 `group_by` 和正整数 `max_per_group`。例如 `group_by=:source, max_per_group=1` 让每个查询最多保留每个来源的一条记录。缺少该字段的记录共用一组，空字符串单独成组。省略两项时不设分组限制。

先按元数据和最低分过滤，再按查询余弦从高到低选取，同分按日志顺序。跳过达到限额的组，直到填满 `top_k` 或没有合格记录。启用 MMR 时先按限额填充候选池，再重排。上下文预算最后应用。与完整排序、逐组计数和重算 MMR 的实现对照，5,760 组查询全部一致。

以下测量使用 Zen 4、Julia 1.12.6 和单线程 OpenBLAS。4,096 条合成记忆中每个主题有 4 条近似记录，16 个查询各取 5 条。表中耗时和分配量是整批查询预热后 15 轮的中位数。限额增加了主题覆盖，也降低了平均相关性并增加了计算开销。

| 选取方式 | 每个查询平均主题数 | 平均查询余弦 | 耗时 | 分配字节 |
|---|---:|---:|---:|---:|
| 默认余弦排名 | 2 | 0.821 | 1.379 ms | 59,624 |
| 每个主题最多一条 | 5 | 0.468 | 4.202 ms | 383,936 |
| 同上并启用 MMR，权重 0.5 | 5 | 0.427 | 4.324 ms | 384,528 |

### 多档覆盖率共用排序结果

`evaluate_continuation_curve` 在不同阈值较多时，按组对候选分数排序。排除每题自身的校准组后，其余组的最低和最高阈值决定该题的最小、最大集合及命中变化。随着目标覆盖率提高，每个候选在这两个边界上各至多处理一次。额外工作空间随各题去重后的候选总数线性增长。默认七档以及各组实际采用的阈值均少于 24 个的情况仍使用原算法。

用[覆盖率基准](../benchmarks/continuation_curve.jl)中的 200 道固定 MMLU 评分题、5 个组，在同一进程预热后交替运行两版，取 21 轮中位数。分配量按单次调用累计，不含模型前向。100 和 500 档等间隔覆盖至 1.0。

| 目标覆盖率 | 基线耗时 | 本轮耗时 | 基线分配字节 | 本轮分配字节 |
|---|---:|---:|---:|---:|
| 默认七档 | 0.0668 ms | 0.0685 ms | 23,976 | 23,976 |
| 100 档 | 0.4785 ms | 0.1934 ms | 41,136 | 57,968 |
| 500 档 | 0.5059 ms | 0.2297 ms | 95,488 | 112,320 |

500 档的耗时减少约 55%，每次多分配 16,832 字节。默认七档耗时略增，共享主机计时有波动。300 批随机输入与基线的 31,500 项检查全部通过，另用独立逐组校准核对了两种评分方式下的 100 档结果。

## 第十轮，生成停止原因、记忆多样性和分差评估，以 `8694c43` 为基线

### 记录生成停止原因和实际词元数

通用 `generate` 和 `generate_cached` 默认仍返回 `(output, state)`。传入 `return_details=true` 后，第三项 `details` 包含 `stop_reason`、`prompt_tokens`、`generated_tokens` 和 `total_tokens`。按实际 ID 计数，包含完整提示、跳过的特殊词元和触发停止的词元。例如一个词元中含有被隐藏的停止字符串，该词元仍计入生成量。

同一步触发多个停止条件时，记录的原因按优先级依次为 `:stop_string`、`:stop_token`、`:stop_sequence`、`:token_callback`、`:text_callback`、`:length`。生成预算为零时返回 `:length`，状态不变。最后补发文本时，回调的返回值不会改写原因。

用三种分词器对照基线，`generate` 的 1,500 组随机用例中，默认和详情模式的输出、状态、回调事件与下一次随机数均一致。[生成测试](../test/episodes/episode01_transformer_and_training_foundations/chapter02_gpt_xla_kv_cache/test_kv_cache.jl)另覆盖动态与静态缓存。

### 减少检索结果中的相似记忆

`retrieve_agent_memory`、`search_agent_memory` 及其上下文接口可用 `mmr_lambda` 在查询相关性和多样性间取舍。省略或设为 1 时沿用余弦排名。启用最大边际相关性（MMR）时，先按元数据和 `min_score` 过滤，再从余弦排名靠前的记录中选取。候选池默认取 `min(4 * top_k, 索引大小)` 条。只有传入 `mmr_lambda` 时才能设置 `mmr_candidates`，取值为从 `top_k` 到索引大小的整数。

首条保留最相关记录。之后最大化 `λ × 查询余弦 − (1 − λ) × 与已选记录的最大余弦`，其中 `0 ≤ λ ≤ 1`。同分沿用原排名，返回的 `score` 仍是查询余弦，`rank` 表示选取顺序。上下文预算在重排后应用。与每轮重算全部已选记录相似度的对照实现逐条比较，2,880 组查询全部一致。

在 4,096 条合成记忆上，每个主题有 4 条近似记录。16 个查询各取 5 条，候选池为 20 条。将权重从 1 调到 0.5 后，每次查询覆盖的主题均值从 2 增至 4.9375，命中记录的平均查询余弦从 0.821 降至 0.475。若需保证相关性下限，可同时设置 `min_score`。整批查询的 15 轮耗时中位数从 1.302 ms 增至 1.451 ms，累计分配从 59,624 增至 60,168 字节。

### 分差阈值扫描和仅统计评估

`fit_continuation_margin` 只为每个正分差保存一个带命中标记的浮点数。已有序的分差可直接扫描，其余原地排序。多扫描一次以确定阈值数量，一次分配全部阈值点。同分差的题仍一起计入，最高分并列时仍拒答。与基线的 4,800 项随机对照全部通过。

本轮记忆和评估测试均在 Zen 4 云主机上使用 Julia 1.12.6、单线程 OpenBLAS。下表使用[分流基准](../benchmarks/continuation_triage.jl)的 15,000 道合成题，每题 5 个候选中有 1 个重复项。预热后在同一进程交替测量两版，取 13 轮中位数。每次调用的累计分配和耗时均不含模型前向。

| 任务 | 基线耗时 | 本轮耗时 | 基线分配字节 | 本轮分配字节 |
|---|---:|---:|---:|---:|
| 拟合随机打乱的 15,000 个不同分差 | 124.358 ms | 11.669 ms | 24,546,632 | 960,496 |
| 拟合大量重复分差 | 6.707 ms | 6.404 ms | 405,008 | 120,648 |
| 留出集分差审核 | 1.940 ms | 2.124 ms | 1,312 | 1,312 |

`evaluate_continuation_margin` 和 `evaluate_continuation_triage` 默认保留逐题结果。传入 `summary_only=true` 时仍校验输入并保留汇总统计，返回 `results=nothing`。在上述重复分差样本中，本轮两项评估从完整模式切到仅统计模式，分配量分别从 826,264 降至 704 字节、从 1,713,848 降至 1,040 字节。

收益主要集中在不同阈值很多的拟合任务。留出集审核耗时略增，另一次分进程测量中，重复分差拟合也从 2.833 ms 增至 6.446 ms。共享主机计时波动较大。

## 第九轮，按文本停止生成、记忆词元预算和分组评估，以 `e22396b` 为基线

### 在文本结束标记前停止输出

字符串版 `generate` 和 `generate_cached` 支持 `stop_strings`，可传单个非空 UTF-8 字符串，或由这些字符串组成的向量或元组。传入 `nothing`、空向量或空元组可关闭匹配。生成器按 `skip_special_tokens` 过滤特殊词元后，只匹配新增文本。最先完成的标记生效，同时完成时取最长的一个。

例如设置 `stop_strings=("🌍", "你🌍")`，生成 `A你🌍` 时，`on_text` 只收到 `A`。返回值包含提示词和 `A`。`on_token` 仍收到触发停止的词元 ID，该词元中位于标记之后的内容也不会显示。可能属于标记的前缀会暂缓输出，若因长度或回调提前结束，未匹配的前缀会补发。

[生成测试](../test/episodes/episode01_transformer_and_training_foundations/chapter02_gpt_xla_kv_cache/test_kv_cache.jl)覆盖动态和静态 KV 缓存、跨词元标记及不完整的提示字节。若提示以单字节 `0xe4` 结尾，随后生成 `A`，默认替换模式返回 `�A`。提示自身的替换符不会传给回调或触发 `stop_strings="�"`。若新字节补全了汉字，该字仍参与匹配。

### 按使用记忆的模型计算词元数

`retrieve_agent_memory_context` 和 `search_agent_memory_context` 要求 `max_context_tokens` 与 `tokenizer` 成对传入。请显式指定读取记忆的模型所用的分词器。计数范围是 `length(encode(tokenizer, context.rendered; add_special_tokens=false))`，包括警告、标签和转义后的 JSON，排除查询和外层聊天模板。

可以同时设置 `max_context_bytes`，两项上限都要满足。按排名在前 `top_k` 条中逐条尝试，跳过放不下的整条记录。任一上限为零或没有记录可用时返回 `nothing`。普通分词器需要对每次通过字节检查的候选上下文整体编码，才能计入跨边界合并。未做归一化的 `ByteTokenizer` 可直接按字节计数。

用五种分词配置逐次完整渲染并编码作对照，800 次请求的 3,747 项检查全部通过。测试中同一段 272 字节的记忆，默认字节分词器计 272 个词元，小型 Qwen3 测试分词器计 270 个。后者的预算从 270 减至 269 时，保留的记录从第 2、4 条变为仅第 2 条。

### 分组校准与覆盖率曲线

`evaluate_continuation_splits(reports, targets, groups; summary_only=true)` 保留每组的全部统计量和集合大小分布，返回 `results=nothing`。默认仍提供逐题结果。分组评估和 `evaluate_continuation_curve` 共用连续存放的排序分数，跳过没有分组实际采用的集合大小。分组评估还会合并同一门槛下相同集合大小的计数变化。与基线的 3,250 项随机对照全部通过。

在 Zen 4 云主机上用 Julia 1.12.6 和单线程 OpenBLAS，预热后在同一进程交替测量两版源码，取 13 轮中位数。输入为 16,384 道已评分的合成题，分成 16 组，每题 5 个候选中有 1 个重复项。分配量为单次调用累计字节，不含模型前向。

| 任务 | 基线耗时 | 本轮耗时 | 基线分配字节 | 本轮分配字节 |
|---|---:|---:|---:|---:|
| 完整分组评估 | 10.088 ms | 8.414 ms | 5,145,896 | 1,788,776 |
| 仅保留分组统计 | — | 7.446 ms | — | 1,264,352 |
| 七档覆盖率曲线 | 11.215 ms | 9.316 ms | 2,411,128 | 1,362,688 |

完整分组评估和曲线的分配量分别减少 65.24% 和 43.48%。在另一个 2,048 道题、5 组、每题 64 个不同候选的用例中，完整分组评估从 18.490 ms 增至 19.235 ms，慢了 4.03%。共享主机耗时有波动。仓库内的[分组基准](../benchmarks/continuation_splits.jl)另用 2,048 道题、4 至 64 组，对照逐组独立校准的结果。

## 第八轮，流式文本、上下文字节预算和温度校准，以 `71aa925` 为基线

### 接收完整的 UTF-8 片段

字符串版 `generate` 和 `generate_cached` 可以在生成期间把新文本交给 `on_text`。当中文字符或表情拆成几个词元时，回调会等到字节齐全才收到字符。下面用随机初始化的小模型验证输出拼接。

```julia
using LifeAI, Lux, Random
tokenizer = fit_tokenizer("你好世界")
model = GPTModel(length(tokenizer), 8, 2, 1; max_seq_len=48)
ps, st = Lux.setup(Xoshiro(107), model)
pieces = String[]
text, state = generate_cached(model, ps, st, tokenizer, "你好";
    cache=:static, max_new_tokens=32, temperature=0,
    on_text=piece -> push!(pieces, piece))
@assert text == "你好" * join(pieces)
```

同步回调 `on_token(id)` 先接收词元 ID，`on_text(piece)` 再接收非空文本。任一回调返回 `:stop` 都能在当前词元后停止，不会再运行一次前向。返回的完整字符串包含提示词，流式回调只发送新增内容。可将 `on_text` 设置为 `piece -> print(piece)`。

一个 BPE 词元可能同时包含完整字符和下一字符的部分字节。生成结束时，默认的 `decode_errors=:replace` 会为未完成的字符输出替换符，即使回调请求停止，也可能再收到一次尾部片段。`:strict` 会在遇到无效字符时报错。两种模式都遵守 `skip_special_tokens`。自定义分词器需要支持逐词元拼接的 `decode_bytes`。本轮未改动 XLA 生成路径。

### 按实际渲染字节数选取整条记忆

`retrieve_agent_memory_context` 和 `search_agent_memory_context` 新增 `max_context_bytes`。先执行过滤和排名，再按分数顺序在前 `top_k` 条中选取。过长记录会被跳过，后面的短记录仍可入选。不会截断文本或从 `top_k` 以外补位。入选记录从 1 开始重新编号。没有记录放得下时返回 `nothing`。省略预算保持原有行为。

```julia
using LifeAI

mktempdir() do dir
    store = load_agent_memory_store(joinpath(dir, "journal.jsonl"); create=true)
    append_agent_memory!(store, repeat("旧记录", 100); id="long")
    append_agent_memory!(store, "从北门进入"; id="north")
    index = build_agent_memory_index(store, Float32[1 3; 0 4])
    context = retrieve_agent_memory_context(index, "入口", Float32[1, 0];
        top_k=2, max_context_bytes=256)
    @assert only(context.hits).id == "north"
    @assert ncodeunits(context.rendered) <= 256
end
```

上例保留 `north`，完整上下文共 231 字节。预算包含提示警告、标签、JSON 转义、标点和换行，不含查询及其余提示词。它限制 UTF-8 字节数，不能直接换算为模型词元数，也不会取消嵌入与排名计算。

在 256 条同分合成记录上，前 128 条较长。无限制时渲染 795,475 字节。设置 1,024 字节上限后选入第 129 至 148 条，渲染 991 字节。两种结果包含的记录不同。与每次加入候选都重新渲染完整上下文的方法对照，4,362 项检查全部一致。

### 温度搜索共用连续分数数组

[基准脚本](../benchmarks/continuation_calibration.jl)在已有候选得分上搜索 12 档温度。分数按原题序连续存储，每道题记录对应片段的结束位置，减少逐题复制。调用 `evaluate_continuations(reports, targets; summary_only=true)` 时，返回值保留总体统计，`results=nothing`。为维持原有浮点归约顺序，仍按题保存两项损失，内存占用随题数线性增长。

以下为 Zen 4 云主机、Julia 1.12.6、单线程 OpenBLAS 的 15 次预热后测量中位数。输入为 16,384 道合成题，其中 14,336 道有对应标准答案。数字为单次调用累计分配字节，不含模型前向。

| 任务 | 对照 | 本轮 | 减少 |
|---|---:|---:|---:|
| 温度搜索 | 5,374,832 | 1,410,344 | 73.76% |
| 完整评估与仅统计对比 | 803,832 | 263,128 | 67.27% |

同进程交替运行时，温度搜索从 44.37 ms 降至 35.46 ms。分进程在共享主机上运行时，从 33.28 ms 增至 39.54 ms。当前证据支持减少内存分配，未能确认稳定的时间收益。

```sh
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. benchmarks/continuation_calibration.jl
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=/path/to/71aa925 benchmarks/continuation_calibration.jl
```

## 第七轮，序列停止、增量记忆和候选集合评估，以 `52a2f3f` 为基线

本轮在 Zen 4 云主机上使用 Julia 1.12.6、单线程 OpenBLAS。表中分配量为每次调用累计分配的字节。共享主机上的耗时仅供复现对照。

### 一个结束标记对应多个词元

`generate` 和 `generate_cached` 支持 `stop_token_sequences`。下例中 `2, 3` 和 `5, 6, 7` 分别代表两个结束标记的一基 ID 序列，实际使用时需要按模型的分词器替换。任一序列完整出现、遇到单词元停止 ID 或回调返回 `:stop` 都会结束生成。

```julia
seen = Int[]
ids, state = generate_cached(model, ps, st, prompt_tokens;
    max_new_tokens=32, cache=:static, stop_token_ids=eos_id,
    stop_token_sequences=[[2, 3], [5, 6, 7]], on_token=id -> push!(seen, id))
@assert ids[length(prompt_tokens)+1:end] == seen
```

只匹配本次请求新生成的词元，提示词尾部不参与。结束序列保留在输出中，每个词元都会传给回调。匹配器会在第一次前向前复制序列并计算各自的 KMP 前缀表，可以处理重叠前缀和跨滑窗匹配。单条序列不能为空，全部序列合计最多 1,000,000 个 ID。每个词元都要更新各条序列的匹配状态。大量独立的单词元标记适合放进 `stop_token_ids`。

[生成测试](../test/episodes/episode01_transformer_and_training_foundations/chapter02_gpt_xla_kv_cache/test_kv_cache.jl)覆盖滑窗、动态和静态 KV 缓存，包含回调中修改输入数组的情况。对照基线时，两种温度下三条路径的默认结果、模型状态和后续随机数均一致。命中四词元结束序列后，结果也与限定相同生成长度的对照一致。本轮未改动 XLA 路径。

### 追加日志后只编码新记录

```julia
using LifeAI

mktempdir() do dir
    store = load_agent_memory_store(joinpath(dir, "journal.jsonl"); create=true)
    append_agent_memory!(store, "西门"; id="west")
    old = build_agent_memory_index(store, reshape(Float32[1, 0], 2, 1))
    append_agent_memory!(store, "北门"; id="north")
    fresh = refresh_agent_memory_index(old, store, reshape(Float32[0, 1], 2, 1))
    @assert only(retrieve_agent_memory(fresh, Float32[0, 1]; top_k=1)).id == "north"
    @assert old.store_sha256 != fresh.store_sha256 == agent_memory_fingerprint(store)
end
```

传入向量时只提供追加部分，列顺序与日志一致。也可调用 `refresh_agent_memory_index(bundle, old, store; batch_size=8)`，由模型只编码新增文本。必须沿用原有的嵌入模型、分词器和设置，模型更换时请重建索引。新旧批次的填充差异可能影响新向量的末位。旧向量逐位复制，旧索引仍可使用，基于旧日志生成的上下文不能当作新快照的上下文。

刷新使用已加载的日志。若其他进程追加了内容，需要先重新加载。刷新会核对前缀记录及指纹，日志没有变化时返回原索引。新增记录时仍需扫描日志和复制完整矩阵，节省的是已有文本的模型计算。

使用[第 22 章小型 BF16 测试模型](../test/episodes/episode05_deployment_memory_and_sampling/chapter22_qwen3_embedding_memory/test_qwen3_embedding_memory.jl)，在原有 64 条记录后追加 2 条，批量大小为 8。预热后交替执行 11 次取中位数，完整重建耗时 8.486 ms，分配 5,977,472 字节。增量刷新耗时 0.675 ms，分配 332,760 字节。本例两种方式的指纹、文本、ID 和 Float32 向量逐位一致。该模型只有两层、隐藏维度为 8，计时不能外推到生产模型。

### 只计算统计量时不保留逐题预测

`evaluate_continuation_sets(calibration, reports, targets; summary_only=true)` 逐题校验输入，统计命中、集合大小与单项准确率，返回 `results=nothing`。默认仍然包含逐题结果。两条路径都直接比较对数概率，在边界保留等号，避免为每道题构造布尔掩码。

[复现脚本](../benchmarks/continuation_sets.jl)使用 15,000 道已评分的合成题，每题 5 个候选，含一个重复候选。空集、单选和双选各占三分之一。下表为预热后 9 次测量的中位数，不包含模型前向。

| 输出 | 基线耗时 | 本轮耗时 | 基线分配字节 | 本轮分配字节 |
|---|---:|---:|---:|---:|
| 预测集合 | 5.547 ms | 3.773 ms | 4,640,896 | 2,720,624 |
| 完整评估 | 96.941 ms | 12.271 ms | 15,478,016 | 3,667,008 |
| 仅统计 | — | 2.575 ms | — | 848 |

```sh
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. benchmarks/continuation_sets.jl
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=/path/to/52a2f3f benchmarks/continuation_sets.jl
```

## 第六轮，生成停止、稀疏筛选与候选决策，以 `f4fcdb8` 为基线

### 收到目标词元后停止

`generate` 和 `generate_cached` 可通过 `stop_token_ids` 指定一个或多个一基词元 ID，或在 `on_token(id)` 中返回 `:stop` 主动结束。以下示例在收到结束词元或生成 16 个新词元时停止。假定提示词和请求的完整长度上限可以装入模型窗口。

```julia
seen = Int[]
function receive_token(id)
    push!(seen, id)
    return length(seen) >= 16 ? :stop : nothing
end
ids, state = generate_cached(model, ps, st, prompt_tokens;
    cache=:static, max_new_tokens=64, temperature=0,
    stop_token_ids=eos_id, on_token=receive_token)
@assert ids[length(prompt_tokens)+1:end] == seen
```

- 只检查新生成的词元。省略停止条件时保留原来的固定长度行为。停止集合在生成前复制，支持整数、向量、元组和集合。
- 回调同步运行，停止词元也会传给回调并保留在返回的 ID 中。回调异常传给调用方。使用字符串入口时，最终文本仍受 `skip_special_tokens` 影响。
- 命中后不会多运行一次前向或抽样。KV 路径仍按完整预算检查容量。静态缓存会预先分配，无法预知实际停止时刻。本轮仅涉及普通和 KV 缓存生成。

[停止测试](../test/episodes/episode01_transformer_and_training_foundations/chapter02_gpt_xla_kv_cache/test_kv_cache.jl)为输出层添加计数器，并检查回调顺序、层状态和下一次随机抽样。随机小型 GPT 的滑窗、动态缓存和静态缓存分别进行贪心与随机采样，6 组未设置停止条件的结果均与基线一致。

### 只给匹配记录排名

[稀疏筛选基准](../benchmarks/memory_sparse_filters.jl)在合成的 4,096 条记录中按元数据筛选，取前 5 名。筛选命中比例不超过 1/32 时，同一批查询共用一份按文档顺序排列的匹配下标。在 64 位主机上，这些下标的有效载荷最多相当于一行 Float32 分数的 1/16。筛选全部命中时省略掩码操作。

缩小矩阵乘法有时会改变浮点归约顺序，所以仍计算完整相似度，只缩小排名范围。两版 48 组命中文档与 Float32 分数的原始比特摘要一致。下表取 `bucket="7"` 的 16 条匹配记录、32 条查询，预热后交替运行两版 9 次，列出中位数。

| 向量维度 | 基线耗时 | 本轮耗时 | 变化 |
|---:|---:|---:|---:|
| 16 | 930.7 μs | 676.3 μs | 减少 27.3% |
| 64 | 3,020.2 μs | 2,679.0 μs | 减少 11.3% |
| 1,024 | 58.98 ms | 62.89 ms | 增加 6.6% |

高维时，完整矩阵乘法占主导，耗时也受共享主机负载影响。同为 1,024 维，加上所有记录都满足的 `source="notes"` 条件时，耗时从 70.40 ms 降至 61.95 ms。稀疏索引本身会分配空间，例如 16 维、128 条匹配记录时，累计分配从 103,400 B 增至 104,264 B。

### 评分后的作答、分流与审核

[决策基准](../benchmarks/continuation_triage.jl)使用 15,000 道合成题，每题 5 个候选，其中 1 个与前面的词元序列重复。每 11 题有 1 题缺少正确选项。自动作答、给出候选和交给人工复核各占 5,000 题。两版预热后各运行 9 次，表内为每批的中位数。

| 工作负载 | 基线耗时 | 本轮耗时 | 基线分配 (B) | 本轮分配 (B) |
|---|---:|---:|---:|---:|
| 分差评估 | 59.873 ms | 2.957 ms | 21,999,264 | 827,400 |
| 作答审核 | 53.893 ms | 1.734 ms | 17,780,112 | 1,312 |
| 分流评估 | 73.376 ms | 4.347 ms | 28,437,216 | 1,713,848 |
| 候选提示审核 | 54.112 ms | 3.611 ms | 19,599,424 | 528 |

批量调用复用去重和分数缓冲区。审核只保留计数，返回逐题报告时仍复制每行可变的候选下标。两种评估的 `results` 向量显式使用联合元素类型，逐行字段、取值和顺序不变。按具体 `eltype` 分派的调用方需核对兼容性。候选数超过 8 时仍可能为字典去重分配内存。这里的计时从已有候选分数开始，未包含模型前向。

### 复现第六轮

使用 Zen 4、Julia 1.12.6 和单线程 OpenBLAS。下面的检索命令分开运行两版，便于比较每行的命中摘要。与交替测量相比，单独运行时 16 维的同一组从 1,036.32 μs 降至 760.59 μs，64 维和 1,024 维的耗时变化方向均发生过反转。请在目标机器上重测。

```sh
export OPENBLAS_NUM_THREADS=1
baseline=$(mktemp -d)
git archive f4fcdb8 | tar -x -C "$baseline"
for project in "$baseline" .; do
  julia --threads=1 --startup-file=no --project="$project" -Cnative,-avx512bf16,-avx512fp16 benchmarks/memory_sparse_filters.jl
  julia --threads=1 --startup-file=no --project="$project" -Cnative,-avx512bf16,-avx512fp16 benchmarks/continuation_triage.jl
done
```

## 第五轮，按请求分配的生成与检索缓冲区，以 `628665a` 为基线

使用 Zen 4 云主机、Julia 1.12.6 和单线程 OpenBLAS。每个工作负载先预热，再取 9 次调用的中位数。表内为每次调用的累计分配量。共享 CPU 的时间会波动，结果不代表真实权重或 GPU 性能。

| 工作负载 | 对照 (B) | 优化后 (B) | 减少 |
|---|---:|---:|---:|
| GPT 滑窗生成 8 个词元，全位置投影对比末位投影 | 77,437,368 | 25,583,736 | 66.96% |
| GPT 缓存生成 64 个词元，动态缓存对比静态缓存 | 23,185,008 | 18,700,352 | 19.34% |
| 智能体检索 1,024 条向量 | 4,793,488 | 603,536 | 87.41% |
| 智能体分批检索 1,024 条文本，重放向量 | 9,127,216 | 761,648 | 91.66% |
| 200 道 MMLU 题，100 档覆盖目标 | 2,063,528 | 53,928 | 97.39% |
| 同一批题，500 档覆盖目标 | 2,181,880 | 108,280 | 95.04% |

### GPT 滑窗与缓存生成

[生成基准](../benchmarks/gpt_generation.jl)使用随机初始化的两层 GPT，隐藏维度 64，词表 16,384，窗口 512，提示词长 96，贪心解码。对比在同一进程内交替执行，包含完整请求的分配，并核对生成的词元和层状态。

`generate` 仍会计算窗口中每个位置的 Transformer 隐状态。标准 GPT 输出层只对最后一个位置做归一化和词表投影。训练、直接调用模型和使用自定义末层的生成仍保留完整前向。第一个对照通过三参数模型包装器执行原来的全位置投影。改变矩阵乘法形状可能引起微小舍入差异，在接近并列的分数上可能影响选词。

`generate_cached` 默认使用动态缓存。若已知输出长度上限，可设置 `cache=:static`。生成最后一个词元后无需再把它传回模型，所以本例只要 96 + 64 − 1 = 159 个缓存位置。提示词与需要送回模型的词元必须能装入模型窗口。生成长度为零时不分配缓存。

```julia
ids, state = generate_cached(model, ps, st, prompt_tokens;
    cache=:static, max_new_tokens=64, temperature=0)
```

### 逐批检索与候选覆盖率

[检索基准](../benchmarks/memory_query_batches.jl)使用 64 条记录和 1,024 维 Float32 向量。元数据过滤保留其中 8 条，每次取首名。32 条查询重复 32 次，文本路径每批重放相同的 32 列查询向量，以排除模型前向开销。两版返回的文档 ID 和分数摘要一致。新的查询路径在每批嵌入完成后立即排序，后续查询复用一列归一化缓冲区和一行文档分数。

原生 Qwen3 文本检索在没有记录符合 `metadata_filter` 时保留分词、参数和形状检查，跳过模型前向。第三方 `embed_texts` 方法保留自己的输入与输出校验。

[曲线基准](../benchmarks/continuation_curve.jl)使用仓库中已冻结的分数，把 200 道题分成 5 组轮换。表中比较两版的 `combined`，采用 `-O0`。每批题复用归一化缓冲区。计算覆盖曲线时，只累计各组的命中数和保留选项数，省去每一档的逐题报告与直方图。所有 15 个输出字段与对照一致。需要逐组明细时仍可调用 `evaluate_continuation_splits`。

### 复现第五轮

在已安装锁定依赖的仓库根目录运行。生成脚本在当前版本内切换两个计算路径。检索和曲线脚本分别加载两版源码，比较输出中的 `median_bytes` 或 `combined.bytes`。

```sh
export OPENBLAS_NUM_THREADS=1
baseline=$(mktemp -d)
git archive 628665a | tar -x -C "$baseline"
julia --startup-file=no --project=. -Cnative,-avx512bf16,-avx512fp16 benchmarks/gpt_generation.jl
for project in "$baseline" .; do
  julia --startup-file=no --project="$project" -Cnative,-avx512bf16,-avx512fp16 benchmarks/memory_query_batches.jl
  julia --startup-file=no --project="$project" -Cnative,-avx512bf16,-avx512fp16 -O0 benchmarks/continuation_curve.jl
done
```

## 第四轮，采样、候选评估和任务记忆，以 `b6148dd` 为基线

本轮在 Zen 4 云主机上使用 Julia 1.12.6 和单线程 OpenBLAS。两版使用同样的输入，分别加载相关源码，预热后比较每次调用累计分配的字节数。基准不包含模型前向，不能用来推算端到端推理速度。

| 工作负载 | 基线 (B) | 本轮 (B) |
|---|---:|---:|
| 通用生成，单步主机采样 | 1,216,528 | 112 |
| 1,024 题分别评估 12 档温度 | 13,969,584 | 616,240 |
| 同一批题一次选温 | 1,003,696 | 285,200 |
| 10,000 条记忆中取 1 条同任务事件 | 11,305,136 | 165,880 |

### 采样工作区的生命周期

`generate`、`generate_cached` 和 `generate_xla_cached!` 的主机采样都支持 `top_k`、`top_p` 和 `min_p`。正温度下按此顺序筛选。不同请求独享缓冲区，贪心解码不需要采样缓冲区。只保留少数候选时，对入选项计算指数，同时保留原有 Float32 概率归约和临界值处理。

[采样基准](../benchmarks/sampling_workspace.jl)用 151,936 个 Float32 分数，温度 0.8，top-k 40，top-p 0.9。最后一行对比旧版每步重新分配和新版已预热的请求，包含随机数生成和选词，交替测量 51 次取中位数。首次建立缓冲区的成本未计入。前几行比较分布计算，另设 `min_p=0.1`，两版都已复用缓冲区。

### 评估与温度校准

[校准基准](../benchmarks/continuation_calibration.jl)使用合成分数和固定种子，1,024 题中 896 题有正确选项。两种方法都选中了温度 3。这里使用 `-O0`，交替测量 15 轮。批量评估复用临时数组，小候选集直接在已保留的下标中查找重复项。正确答案缺席时仍会检查分数格式。

非常小的概率差也会影响选温。两个选项相差 372.7 时，温度 1 下两项平方误差分别舍入为零，但它们的和可表示为最小正 Float64。现在先按二的幂放大，求和后缩回，在温度 1 和 0.9 之间能按 Brier 分数选出 0.9。详见[回归用例](../test/episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_calibration.jl)。

```sh
mkdir -p artifacts
git show b6148dd:src/generation/sampling.jl > artifacts/sampling-before.jl
julia --project=. -Cnative,-avx512bf16,-avx512fp16 benchmarks/sampling_workspace.jl artifacts/sampling-before.jl
julia --project=. -O0 benchmarks/continuation_calibration.jl
julia --project=/path/to/b6148dd -O0 benchmarks/continuation_calibration.jl
```

任务记忆基准和过滤示例见下文的[按来源和任务检索持久记忆](#按来源和任务检索持久记忆)。

## 第三轮，语义记忆检索，以 `14925e2` 为基线

使用 10,000 篇文档、256 维 Float32 向量和 8 条查询，一次传入所有查询列。两版的命中文档、顺序和分数逐项一致。

| 每条查询返回条数 | 基线 (B) | 本轮 (B) | 减少 |
|---|---:|---:|---:|
| 5 | 59,024 | 58,032 | 1.68% |
| 64 | 1,430,064 | 149,072 | 89.58% |

此前 `top_k > 16` 时，每条查询都为整份文档库分配排序索引。本轮让一批查询复用同一块索引缓冲区。先保留前 `k` 篇文档，后续只接纳得分严格高于当前入选下限的文档。缓冲区装满时，按得分降序、文档序号升序选出第 `k` 项，保留排名不低于它的文档并更新下限。扫描结束后再排出前 `k` 项的最终顺序。分数逐渐升高或 `k` 接近文档数时，额外排序可能增加耗时。

## 第二轮，以上一轮提交 `a449f1a` 为基线

| 工作负载 | 上一轮 (B) | 第二轮 (B) | 减少 |
|---|---:|---:|---:|
| GPT-2 分词，32 轮中英对话 | 920,144 | 152,296 | 83.45% |
| Flint 分词，64 轮混合文本 | 349,960 | 49,416 | 85.88% |
| Ripple 分词，同上 | 685,056 | 98,656 | 85.60% |
| 拆分 55 万个 Unicode 字符 | 6,314,024 | 1,400,192 | 77.82% |
| 按种子和文档 ID 划分 2,048 篇文档 | 51,269,928 | 2,701,072 | 94.73% |
| 构造 126,976 个重叠训练窗口 | 9,644,496 | 4,136,944 | 57.11% |
| 贪心选词，151,936 个 logits | 3,503,472 | 464 | 99.99% |
| 采样选词，同一词表，top-k 40，top-p 0.9 | 4,792,536 | 1,270,432 | 73.49% |
| 仅计算上述采样分布 | 1,877,320 | 1,269,728 | 32.36% |
| 建立 10,000 篇、256 维精确索引 | 22,708,480 | 11,428,408 | 49.67% |
| 一次检索 8 条查询，取前 5 名 | 67,984 | 59,024 | 13.18% |
| 加载 4,000 条 JSONL 日志 | 44,478,976 | 20,926,976 | 52.95% |

贪心和采样两行都包含每步追踪摘要，关闭完整 logits 和概率分布快照。贪心路径单次扫描找出原始精度下的前两名，无需为整个词表分配排序索引。采样路径仅在要求完整追踪时生成候选词列表。单独的分布测量已包含在采样选词耗时中，不能相加。

训练窗口使用 8 篇各 16,384 个 token 的文档，窗口长 512，步长 1，每批 32 个窗口。统计训练目标的总字节数时，重叠部分使用滚动求和，跨文档时重新计算。两版在这一步均分配 0 字节。该输入下统计耗时中位数从 66.4 ms 降到 0.68 ms，不能据此推算整个训练过程的加速比。

在 x86-64 的 LLVM 18 环境下，BF16 到 Float32 的向量转换可能触发编译器错误。主机采样路径直接将 BF16 的 16 位移入 Float32 的高半部分。`test/support/bf16_native_smoke.jl` 在向量及视图上检查全部 65,280 种有限位模式。

## 第一轮，`7150222` 至 `a449f1a`

| 工作负载 | 基线 (B) | 第一轮 (B) | 减少 |
|---|---:|---:|---:|
| Qwen3 分词，32 轮重复中英对话 | 29,244,832 | 261,736 | 99.11% |
| 151,936 个 Float32 logits，温度 0.8，top-k 40，top-p 0.9 | 7,973,432 | 1,877,320 | 76.46% |
| 10,000 篇、256 维，逐条检索 8 次，取前 5 名 | 1,657,360 | 351,440 | 78.80% |
| 同一组查询，基线逐条检索，本轮一次传入 8 列 | 1,657,360 | 67,984 | 95.90% |
| 末 token 池化，16 维、长度 1,024、32 条序列 | 287,184 | 6,352 | 97.79% |
| 加载 4,000 条 JSONL 日志 | 319,588,632 | 44,478,976 | 86.08% |
| 计算上述日志的规范 SHA-256 指纹 | 14,670,296 | 8,304,688 | 43.39% |

## 只返回达到最低相似度的记忆

`retrieve_qwen3_semantic_memory` 和 `search_qwen3_semantic_memory` 接受可选的 `min_score`，向量和文本查询共用同一规则。默认值 `nothing` 保留原有的前 `top_k` 条。设置阈值后，每组只返回分数大于或等于阈值的条目。阈值必须是 `[-1, 1]` 内的有限实数，不接受布尔值。`top_k` 仍须介于 1 和文档总数之间。

下面三个查询依次命中两条、零条和一条。空结果保留原来的查询位置，同分按文档原序排列。

```julia
using LifeAI

memory = Qwen3SemanticMemory(["东门", "东站", "北门"], Float32[1 1 0; 0 0 1])
queries = Float32[1 -1 0; 0 0 1]
groups = retrieve_qwen3_semantic_memory(memory, queries; top_k=3, min_score=0.8)
@assert [[hit.text for hit in group] for group in groups] ==
    [["东门", "东站"], String[], ["北门"]]
```

持久记忆的 `retrieve_agent_memory` 与 `search_agent_memory` 也支持该参数。若没有命中，`retrieve_agent_memory_context` 和 `search_agent_memory_context` 返回 `nothing`，可以直接传给智能体的 `memory_context` 参数。显式构造的 `AgentMemoryContext` 仍要求至少一条命中。

阈值比较发生在排名后、复制元数据前，使用返回的 Float32 分数直接与给定阈值比较。它能减少低分条目的元数据复制，计算相似度时仍需遍历全部文档。

## 按来源和任务检索持久记忆

同一份日志可以记录多个任务。用 `metadata_filter` 指定需要的字段后，只有每个字段都匹配的记录才参与前 `top_k` 名的竞争。下面查询东区的笔记。西区记录的余弦分数是 1，东区记录为 0.6，设置 `top_k=1` 仍能找到东区记录。

```julia
using LifeAI

mktempdir() do directory
    store = load_agent_memory_store(joinpath(directory, "memory.jsonl"); create=true)
    append_agent_memory!(store, "西区入口"; id="west", metadata=(; source="notes", room="west"))
    append_agent_memory!(store, "东区入口"; id="east", metadata=(; source="notes", room="east"))
    index = build_agent_memory_index(store, Float32[1 3; 0 4])
    query = Float32[1, 0]
    filter = (; source="notes", room="east")
    hits = retrieve_agent_memory(index, query; top_k=1, metadata_filter=filter)
    @assert only(hits).id == "east"
    @assert retrieve_agent_memory_context(
        index, "入口", query; top_k=1, metadata_filter=filter, min_score=0.7,
    ) === nothing
end
```

`retrieve_agent_memory`、`search_agent_memory` 和各自的 `_context` 接口都接受这个参数。可传字典或命名元组，键为字符串或符号，值为字符串，区分大小写。缺少字段与字段值为空串不同。空字典或 `nothing` 表示不限制来源。`top_k` 的上限仍是索引总条数，匹配不足时只返回实际命中。日志、指纹和上下文渲染格式保持不变。

每批查询共用一份按记录排列的位掩码。有匹配时仍然对完整向量库计算 Float32 相似度，再屏蔽不匹配的分数，以保持原有精度和同分顺序。GridWorld 按事件类型、任务 ID 和环境规格摘要限定候选，逐条重放入选路线。无匹配事件或重放失败时继续报错。

### GridWorld 混合日志基准

[基准脚本](../benchmarks/gridworld_memory.jl)将第 42 章的 8 条真实事件与 9,992 条普通记录写入临时日志，为每条记录生成固定的 256 维向量。用第二个任务的向量查询第一个任务，检查相似度最高的跨任务事件会被排除，并核对返回文本与按 ID 指定的路线完全一致。测量包括检索、重放校验和上下文构造，不含日志加载、建库或模型前向。

在 Zen 4 云主机上使用 Julia 1.12.6 和单线程 OpenBLAS，分别加载两版相关源码。预热后执行 9 次，单次调用累计分配量的中位数从 `b6148dd` 的 11,305,136 字节降至 165,880 字节，减少 98.53%。两版返回的得分均为 0.07730645，上下文文本摘要一致。这项收益来自避免为整库构造命中对象和复制元数据。该实验使用合成向量，不衡量模型检索准确率。

```sh
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. benchmarks/gridworld_memory.jl
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=/path/to/b6148dd benchmarks/gridworld_memory.jl
```

## 复现

在本轮代码的仓库根目录运行。要对照基线，保留当前脚本路径，将 `--project` 指向已安装锁定依赖的基线检出目录。脚本自动识别是否支持矩阵检索。两次运行须使用相同的 Julia、编译选项和线程数。

```bash
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. benchmarks/cpu_generation_memory.jl
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=/path/to/14925e2 benchmarks/cpu_generation_memory.jl
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=/path/to/a449f1a benchmarks/cpu_generation_memory.jl
OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=/path/to/7150222 benchmarks/cpu_generation_memory.jl
```

## 结果边界

- 分词测试使用仓库小型字节词表。字符映射与请求内的词片段复用可以独立验证，但完整词表、文本重复率和语言都会影响收益。
- 采样保留原词表长度的概率归约，防止 Float32 累积顺序改变临界 token。基准不包括模型前向。
- 检索测试从现成向量开始。批量调用依次计算每个查询，共用一行分数。它不保留查询数乘文档数的分数矩阵。返回不超过 16 条结果时，按插入顺序维护 `k` 个排名索引。更大的 `k` 使用最多 `min(2k, 文档数)` 个索引。
- 文本建库的 `batch_size` 限制每次前向的文本数。索引本身仍需容纳全部文档向量。不同长度文本分组会改变填充，BF16 的微小差异可能影响接近并列的结果。
- 日志由脚本在临时目录中生成。加载后会校验指纹。分块读取沿用原有文件身份、长度、权限与记录校验，指纹逐条更新，不再拼接完整日志。
