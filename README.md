# LifeAI.jl

> 构建有生命感的 AGI，并让它走进真实世界。

LifeAI.jl 是一个长期演进的 Julia/Lux 研究与工程项目。项目不止于实现一个语言模型，而是希望逐步构建能够持续感知、记忆、学习、决策和行动的智能系统，并将这些能力用于机器狗、桌面机器人、具身机器人以及其他可能的智能载体。

这里也是一份公开的学习与构建记录：从关键模型组件开始，理解原理、亲手实现、测试验证、分析性能，再逐步组合成更完整的智能体。

## 项目宗旨

LifeAI.jl 沿四条相互连接的主线持续积累：

1. **模型基础组件**：持续学习和实现 Attention、位置编码、Transformer、训练、推理加速等可复用能力。
2. **智能体核心**：逐步加入记忆、规划、工具使用、反思、多模态理解和持续学习能力。
3. **具身闭环**：让模型通过统一接口连接感知与行动，先在可验证的环境中运行，再走向机器狗、桌面机器人和其他实体设备。
4. **学习过程记录**：用 Chapter 推动小步交付，用 Episode 串联完整能力主线，沉淀结果、实验、失败和认知变化。

这里所说的“有生命感”，不是只让模型表现得像某种人格，而是让系统在长期互动中体现出连续性、状态、记忆、主动性、适应性以及与环境真实连接的行动能力。

## 当前状态

[第 232 章](notes/episodes/episode08_environment_action_loop/chapter232_gridworld_route_profile.md)用 `gridworld_route_profile(explorer)` 查看每一步可选的位置，以及所有乐观最短路都要经过的格子。运行 `julia --project=. scripts/gridworld_route_profile.jl --html > routes.html`，可以在五张地图中逐步查看新观测如何改变最短路。

[第十八轮 CPU 实验](notes/cpu_generation_memory.md)比较了 Float32 采样、按 ID 选取记忆和配对评估。用 `paired_comparison(tasks, baseline, variant; include_costs=true)` 可以分别查看总动作变化和双方都成功时的路线长短。

[第 231 章](notes/episodes/episode08_environment_action_loop/chapter231_gridworld_interior.md)让 GridWorld 在不知道地图大小时，按需优先考虑已确认的行列范围。开启 `prefer_interior=true` 后，始终权衡策略在 12,000 张角落终点地图上多完成 10 张，在 6,000 张内部终点地图上净少完成 4 张。这项偏好默认关闭。运行 `julia --project=. scripts/compare_gridworld_interior.jl --html > interior.html` 可逐步比较路线。

[生成、记忆与评估](notes/cpu_generation_memory.md)补充中等词表的抽样优化、每个来源保留多条记忆时的分组检索，以及按动作预算配对比较两次运行的收益和退步。

[第 230 章](notes/episodes/episode08_environment_action_loop/chapter230_gridworld_bounds.md)比较 GridWorld 在地图尺寸未知和公开时的决策。任务公开尺寸时可传入 `known_size=(宽, 高)`，默认仍只用局部观测。12,000 张图上，始终使用步数权衡策略时，公开尺寸后多完成 10 张，总动作减少 8.25%。运行 `julia --project=. scripts/compare_gridworld_bounds.jl --html > bounds.html` 可同步回放两边的首次分歧。

[CPU 生成、记忆与评估](notes/cpu_generation_memory.md)减少了采样和每组取一条记忆时的分配。用 `gridworld_task_report(tasks, rows; action_budgets=(4,8,16))` 可按多档预算统计已记录的成功率和动作成本。

[第 229 章](notes/episodes/episode08_environment_action_loop/chapter229_gridworld_scout.md)让 GridWorld 在本轮已无法到达时，用剩余步数为下次尝试探路。6,000 张新图上，绕行策略开启探路后少尝试 54 次，多完成 1 张。运行 `julia --project=. scripts/compare_gridworld_scout.jl --html > scout.html` 可查看额外探路的收益和代价。重试还可单独指定 `retry_strategy`，默认延续首轮策略。

[生成、记忆与评估](notes/cpu_generation_memory.md)支持复用过滤后的抽样候选、用 `AgentMemoryFilter` 保存固定筛选结果，以及一次计算多个深度的召回率和平均倒数排名。

[第 228 章](notes/episodes/episode08_environment_action_loop/chapter228_gridworld_tradeoff.md)让智能体在动作预算内比较步数和未知格数。512 种有已知通道的布局中，上一章的绕行策略完成 260 种，按每个未知格加 1 分完成 500 种。另有 6,000 张无先验地图，三次内少完成 2 张。运行 `julia --project=. scripts/compare_gridworld_tradeoff.jl --html > tradeoff.html`，可切换 5 档代价查看成败两类回放。

[CPU 对照](notes/cpu_generation_memory.md)记录宿主端选词、排除名单和配对检验的改进。151,936 词表的贪心选词中位耗时从 999.9 降到 108.2 微秒，未计模型前向。

[第 227 章](notes/episodes/episode08_environment_action_loop/chapter227_gridworld_detour.md)让 GridWorld 绕开已知墙体，优先保留更多条可能的最短路线。49,152 个小图对照条件中，首轮到达次数从 9,584 增至 10,252，总移动减少 12.9%。运行 `julia --project=. scripts/compare_gridworld_detour.jl --html > detour.html` 可逐条查看推测路线和绕路反例。

[生成、记忆与评估](notes/cpu_generation_memory.md)新增词频和出现惩罚、历史窗口与提示词开关。用 `exclude_ids` 可让下一轮检索跳过已读记录。候选审核的预算反推减少了部分置信界计算的分配。

[第 226 章](notes/episodes/episode08_environment_action_loop/chapter226_gridworld_retries.md)让 GridWorld 在重试时保留失败途中见过的路口。49,152 个布局与预算组合中，第一次完成 9,584 个，最多三次完成 11,317 个，额外移动 45,058 步。运行 `julia --project=. scripts/retry_gridworld.jl --html > retries.html`，可改变尝试上限并逐步回放。

[生成、记忆与评估](notes/cpu_generation_memory.md)新增 `repetition_penalty`，普通和缓存生成都可以调整已出现词元的分数。每个主题限取一条的检索基准中，累计分配减少 75.5%。密集覆盖率评估也减少了临时存储。

[第 225 章](notes/episodes/episode08_environment_action_loop/chapter225_gridworld_lookahead.md)给 GridWorld 增加可选的前瞻策略。沿已知通路比较下一处未知格，6 步和 8 步预算下分别多完成 12 个和 20 个任务。运行 `julia --project=. scripts/compare_gridworld_lookahead.jl --html > lookahead.html`，切换一格隐藏的墙，看同一个决定何时能避开死路、何时会多走两步。

[生成、记忆与评估](notes/cpu_generation_memory.md)可用 `min_new_tokens` 推迟显式停止词元，用 `group_by` 与 `max_per_group` 限制每组入选的记忆条数。密集覆盖率评估复用同一批排序结果。

[第 224 章](notes/episodes/episode08_environment_action_loop/chapter224_gridworld_guidance.md)让智能体用旧任务沿途看到的出口探索新路线。穷举固定起终点的 2,048 种 5×3 布局，6 步内从零探索到达 544 次，带着旧观测到达 681 次。运行 `julia --project=. scripts/guide_gridworld_exploration.jl --html > guidance.html` 可同步查看双方当时知道的地图，包括旧观测导致绕路的反例。

[生成、记忆与评估](notes/cpu_generation_memory.md)支持用 `return_details=true` 获取停止原因与实际词元数，用 `mmr_lambda` 减少相似记忆重复入选。分差和分流评估新增仅统计模式。

[第 223 章](notes/episodes/episode08_environment_action_loop/chapter223_gridworld_transfer.md)让智能体把同一地图上不同任务的旧路线接起来，缺少通路时再探索。在 512 种固定端点的 4×3 布局中，5 步内从零探索到达 208 次，仅复用记忆到达 232 次，结合两者到达全部 239 个可达目标。运行 `julia --project=. scripts/transfer_gridworld_routes.jl --html > transfer.html` 可回放六种条件。

[生成、记忆与评估](notes/cpu_generation_memory.md)新增跨词元的文本停止标记 `stop_strings`，支持用读取记忆的模型分词器设置 `max_context_tokens`。分组评估可用 `summary_only=true` 只保留统计量。

[第 222 章](notes/episodes/episode08_environment_action_loop/chapter222_gridworld_revisits.md)把成功探索保存为可验证的记忆。重新加载日志后，智能体沿已经走通过的边规划复访路线。10 个示例由 66 步缩短到 56 步。运行 `julia --project=. scripts/revisit_gridworld.jl --html > revisit.html` 可同步对比两次旅程。

[生成、记忆与评估](notes/cpu_generation_memory.md)支持通过 `on_text` 接收 UTF-8 文本片段，用 `max_context_bytes` 限制检索上下文大小，或用 `summary_only=true` 只计算候选质量统计。温度校准复用连续的分数数组。

[第 221 章](notes/episodes/episode08_environment_action_loop/chapter221_gridworld_exploration.md)让 GridWorld 智能体在没有历史路线时逐步探索。穷举 3×3 地图的 9,216 种起终点和墙体组合，64 步预算下 6,792 个可达任务全部到达，其余 2,424 个全部识别为不可达。运行 `julia --project=. scripts/explore_gridworld.jl --html > exploration.html` 可逐步查看遇到死路后如何折返。

[生成、记忆与评估](notes/cpu_generation_memory.md)支持多词元结束标记、追加日志后只编码新记录，以及用 `summary_only=true` 评估候选集合而不保留逐题预测。

[第 220 章](notes/episodes/episode08_environment_action_loop/chapter220_gridworld_memory_routes.md)让 GridWorld 智能体从当前位置规划已验证的记忆路线。在第 42 章的 8 道旧任务上，确定性规划器全部到达目标，44 次动作通过审计。运行 `julia --project=. scripts/replay_gridworld_memory_routes.jl --task grid/08 --after 12 --html > recovery.html` 可以查看一次预算刚好够用的离线纠偏。

[生成、检索与决策](notes/cpu_generation_memory.md)新增 `stop_token_ids` 和 `on_token`，支持逐词元接收输出和提前停止。稀疏记忆检索缩小排名范围，批量审核复用候选缓冲区。

[第 219 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter219_qwen3_shortlist_budget.md)支持按固定题数反推候选份数和最多允许的遗漏次数。运行 `julia --project=. scripts/plan_shortlist_audit.jl --questions 200,263,264 --pilot 13/40 --html > budget.html` 即可生成离线对照报告。

[CPU 生成与检索](notes/cpu_generation_memory.md)减少了 GPT 滑窗生成的词表投影开销。`generate_cached` 可选 `cache=:static`，按请求长度预分配 KV 缓存。语义检索逐批排序，候选覆盖率曲线复用各档统计缓冲区。

[第 218 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter218_qwen3_shortlist_pilot.md)用独立先导样本估算候选展示率。40 道题中 13 道会给出提示，观测展示率为 32.5%，95% 单侧下界为 20.41%。按 1 次遗漏规划，按下界准备 264 道新题，直接用观测值则需 164 道。[离线命令](scripts/plan_shortlist_audit.jl)新增 `--pilot 13/40`，可导出中文 HTML、JSON 和 CSV。

[CPU 采样、检索和评估](notes/cpu_generation_memory.md)支持在同一次生成中复用采样缓冲区，按来源和任务筛选记忆，再做排名。候选评估复用分数缓冲区，并修正极小 Brier 分数的舍入问题。

[第 217 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter217_qwen3_shortlist_planning.md)在采集前估算审核需要的样本量。按 1 次遗漏、遗漏率上限 10% 和 95% 单侧置信水平规划，至少需要 46 份候选。若展示率固定为 32.5%，准备 164 道题有约 90.46% 的概率收齐候选。[离线脚本](scripts/plan_shortlist_audit.jl)可比较不同假设并导出中文报告。

[第 216 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter216_qwen3_shortlist_audit.md)独立审核候选提示漏掉正确答案的风险。13 份候选中有 1 份遗漏，观测遗漏率为 7.69%，95% 单侧置信上界为 31.63%，超过 10% 的限制。[离线脚本](scripts/mmlu_shortlist_audit.jl)可比较审核前后的提示数量和命中情况。

[第 215 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter215_qwen3_continuation_triage.md)评估模型拒答后能否帮人缩小选择范围。80 道 MMLU 留出题全部需要人工判断，其中 27 道能缩小到两三个选项，24 道保留了正确答案。[离线脚本](scripts/mmlu_triage.jl)可导出中文报告和不含标准答案的逐题记录。

[第 214 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter214_qwen3_margin_audit.md)用独立题集审核作答门槛。模型在 40 道审核题中答了 6 道，全部答错。审核拦下了另外 120 题中原本会给出的 8 个正确答案和 6 个错误答案。[离线脚本](scripts/mmlu_margin_audit.jl)可导出中文报告和逐题对照。

[第 213 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter213_qwen3_continuation_margin.md)按前两名的分差选择作答或拒答。在 Qwen3-0.6B 的 40 道校准题上，作答错误率为 25%。用同一门槛评估另外 160 道题，模型作答 20 道，错了 12 道。[离线脚本](scripts/mmlu_margin_policy.jl)可导出逐题决定、五组对照与中文报告。

[第 212 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter212_qwen3_continuation_curve.md)用 `evaluate_continuation_curve` 比较不同目标覆盖率下能排除多少候选。用 200 道 MMLU 题轮换校准，目标从 80% 提到 90% 后，每轮都保留正确答案的题数从 151 增至 178，其中每轮都能排除至少一项的题数从 80 降至 40。[离线脚本](scripts/mmlu_coverage_curve.jl)可导出 CSV 和可展开的中文 HTML 报告。

[第 211 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter211_qwen3_continuation_splits.md)用 `evaluate_continuation_splits` 检查更换校准题后，正确答案是否仍在预测集合里。[离线脚本](scripts/compare_mmlu_splits.jl)轮换 5 组 MMLU 校准题，目标覆盖率固定为 90%。200 道题中，55 道题保留的选项数发生变化，其中 9 道题的正确答案有时被保留、有时被排除。

[第 210 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter210_qwen3_continuation_sets.md)用独立题集校准候选答案的保留门槛。[离线脚本](scripts/predict_mmlu_sets.jl)同时给出正确答案的覆盖率和每题保留的选项数。目标覆盖率设为 90% 时，160 道 MMLU 评估题中有 151 道保留了正确答案，但有 119 道保留了全部四项。用 `--jsonl` 可以逐题查看结果。

[第 209 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter209_qwen3_continuation_calibration.md)新增 `fit_continuation_temperature`，复用候选分数，按负对数似然或 Brier 分数选择温度。[离线脚本](scripts/calibrate_mmlu_scores.jl)分开读取校准集和评估集，检查题目是否重叠。用仓库内的 40 道题选温度后，其余 160 道题的平均负对数似然从 1.905 降到 1.373，答对题数仍为 52。

[第 208 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter208_qwen3_continuation_quality.md)新增 `evaluate_continuations(reports, targets)`。用标准答案评估候选覆盖率、总体准确率、负对数似然和 Brier 分数。正确答案缺席时仍计入总题数。[离线脚本](scripts/evaluate_mmlu_scores.jl)可以直接复算仓库内 200 道 MMLU 题的参考分数，也能读取已有评测的 JSONL 文件。

[第 207 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter207_qwen3_continuation_distribution.md)新增 `continuation_distribution(reports; temperature=1)`。一次打分后，可以调整温度，查看每条提示词下不同答案的相对权重和熵。重复候选只计一次。[Qwen3-0.6B 示例](examples/qwen3_continuation_distribution.jl)还演示了正确答案缺席时，为什么不能用最高权重判断答案是否正确。

[第 206 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter206_qwen3_prompt_batch.md)让 `score_hf_continuations` 和 `top_hf_continuations` 接受一组已预填充的提示词。共用候选分词和排序，每条提示词分别返回完整分数或前 K 名。[Qwen3-0.6B CPU 基准](benchmarks/hf_prompt_batch.jl)中，三条预填充提示词从 63 个单词元标签中各取前 5 个不同答案，逐条传入字符串需要 318.19 微秒，整组传入需要 120.64 微秒。

[第 205 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter205_qwen3_distinct_top.md)为 `top_hf_continuations` 增加 `distinct=true`。相同词元序列只占一个名额，返回首次出现的下标，默认仍保留重复项。[Qwen3-0.6B 示例](examples/qwen3_distinct_top.jl)对照两种排名。[单词元筛选基准](benchmarks/hf_distinct_top.jl)中，复用含 65,536 个不同答案的候选集取前 8 名，单次分配从 526,024 降到 1,728 字节。

[第 204 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter204_qwen3_candidate_reuse.md)新增 `prepare_hf_candidates`。分类标签或选项固定时，可以在不同提示词之间复用候选集，用于完整打分、前 K 名筛选、分差决策和受限生成。[Qwen3-0.6B 实测](benchmarks/qwen3_candidate_reuse.jl)中，提示词预填充后对 63 个单词元选项取前 5 名，每次调用的分配量从 138,656 降到 3,536 字节。一次性准备开销和[长前缀基准](benchmarks/hf_candidate_reuse.jl)另计。

[第 203 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter203_qwen3_continuation_decisions.md)新增 `decide_hf_continuation`，比较分数最高的两个不同答案，支持按分差和多条提示词的首选决定是否作答。Qwen3 和 GPT-2 文本打分会按需分配静态 K/V。[Qwen3-0.6B 对照](benchmarks/qwen3_continuation_decisions.jl)中，29 个提示词元和 2 个候选词元只预留 30 个位置，K/V 数组从整窗的 896 MiB 减到 6.56 MiB，所有候选分数一致。

[第 202 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter202_qwen3_top_continuations.md)新增 `top_hf_continuations`，只取前 K 个候选时可以跳过已无法入选的分支。[Qwen3-0.6B 实测](benchmarks/qwen3_top_continuations.jl)在八个带句号的城市名中选第一名，解码从 8 步减至 1 步，首选和逐词元分数与完整打分一致。Qwen3 MoE 卸载会话也支持跨轮复用提示词。

[第 201 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter201_qwen3_reusable_scoring.md)支持在同一提示词下多次更换候选。Qwen3、GPT-2、Qwen3 BF16 和 Qwen3-VL 可以保留预填充结果，图像和视频也只需处理一次。[真实权重基准](benchmarks/qwen3_reusable_scoring.jl)用 Qwen3-0.6B 比较三组城市名，预填充从三次减到一次，各项分数完全一致。

[第 200 章](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter200_qwen3_scoring_efficiency.md)为文本生成和打分增加末位词表投影，支持 Qwen3-VL 静态缓存与 Qwen3 MoE 卸载会话打分。[提示词一致性示例](examples/qwen3_prompt_consensus.jl)改变题目中的选项顺序，检查多次评分的首选和分差。首选不一致、并列或分差不足时，`continuation_consensus` 会暂不选择。

[完整候选打分](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter199_qwen3_continuation_scoring.md)支持一次比较多个答案。Qwen3、GPT-2、Qwen3-VL 和 Qwen3 BF16 会话都可按对数概率总和或逐词元均值排序。[Qwen3-0.6B 示例](examples/qwen3_continuation_scoring.jl)给三个 JSON 答案打分，复用提示词和共同前缀后只需 6 次解码，逐个评分需要 12 次。

[Qwen3 多词元候选](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter198_qwen3_token_sequences.md)支持用 `allowed_token_sequences` 指定完整答案，例如多个城市名或固定格式的分类结果。视觉批量聊天可逐列配置。[真实权重示例](examples/qwen3_token_sequences.jl)从三个 JSON 对象中选择一个，逐步检查分支概率并解析最终输出。

[Qwen3 词元控制](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter197_qwen3_token_controls.md)支持用 `allowed_token_ids` 限定输出范围，用 `logit_bias` 调整指定词元的分数。文本和视觉生成均可使用，批量聊天支持逐列覆盖。[三选一示例](examples/qwen3_token_controls.jl)用真实权重复算候选概率。[CPU 基准](benchmarks/sampling_workspace.jl)可对照前后版本的 top-p 分配量与耗时。

[Qwen3 频次与出现惩罚](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter196_qwen3_penalties.md)支持用 `presence_penalty` 调低已出现词元的分数，用 `frequency_penalty` 对重复次数更多的词元加大调整。文本和视觉生成可共用历史窗口规则，批量聊天支持逐列设置。CPU 采样复用请求内的分数与概率缓冲区。[真实权重对照](examples/qwen3_min_p.jl) · [分配量基准](benchmarks/sampling_workspace.jl)

[Qwen3 相对概率采样](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter195_qwen3_min_p.md)支持在 top-k 和 top-p 之后用 `min_p=0.1` 保留概率至少为最高值十分之一的词元。Qwen3-VL 批量聊天可以逐列设置阈值。另有[真实权重示例](examples/qwen3_min_p.jl)逐步复算候选和采样概率，以及[CPU 基准](benchmarks/sampling_top_k.jl)测量小 k 筛选的耗时与分配。

[Qwen3 逐词元对数概率](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter194_qwen3_logprobs.md)支持用 `top_logprobs=3` 查看选中词元和模型原始分数最高的三个候选。用 `exp(step.model_logprob)` 读取模型在完整词表上给出的概率，与筛选后的 `step.sampled_probability` 对照。Qwen3-VL 批量请求可逐列设置候选数。

[Qwen3 重复惩罚](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter193_qwen3_repetition.md)让贪心解码和采样都能降低近期词元的分数。用 `repetition_penalty=1.1, repetition_window=64, penalize_prompt=false` 可只考虑回答的最近 64 个词元。Qwen3-VL 批量聊天支持每列独立设置，默认保持原有行为。

[Qwen3 停止词](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter192_qwen3_stop_strings.md)支持用 `stop_strings` 在指定文字出现时结束生成。停止词可以跨多个词元，流式输出和最终回答都隐藏命中的文字。Qwen3-VL 批量聊天可为每列单独设置，XLA HTTP 服务支持 `options.stop`。

[Qwen3 流式文本](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter191_qwen3_text_stream.md)支持在 `generate_hf_text`、BF16 和 XLA 会话、Qwen3-VL 聊天中用 `on_text` 接收完整的 UTF-8 片段。批量聊天按列拼接跨词元的汉字与表情，回调返回 `:stop` 只结束当前会话。

[Qwen3-VL 混合批量生成](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter190_qwen3_vl_mixed_batch.md)支持在同一批里分别使用贪心和采样，按会话调整温度、top-k 和 top-p。单条与批量接口都可通过 `on_token` 逐步接收词元，批量回调返回 `:stop` 只结束当前会话。[CPU 示例](examples/qwen3_vl_mixed_batch.jl)用一张图演示两种策略和提前停止后的重放。

[预训练 Stable Diffusion 1.5 与 LoRA](notes/episodes/episode17_pretrained_sd/README.md)支持从固定镜像下载原版 SD 1.5 权重、校验 safetensors、文生图和微调 U-Net 注意力。Julia 管理图文数据、权重和模型会话，可选的本地 Diffusers 与 PEFT 后端执行 CPU 或 CUDA 计算。[真实照片实验](examples/sd15.jl)使用同一提示词和种子比较基座与微调结果。

[Stable Diffusion 与真实图文训练](notes/episodes/episode16_stable_diffusion/README.md)支持本地 JSONL 图文清单、文本条件 U-Net、VAE 潜空间校准、冻结编码器训练、独立保存与重载推理模型。[CPU 示例](examples/stable_diffusion.jl)在四张公开照片与中文描述上从头训练，输出 32×32 彩色图。该实现使用 LifeAI 自身的权重格式。

[文生图](notes/episodes/episode15_text_to_image/README.md)将 CLIP 的逐词特征通过交叉注意力送入 TextDiT，支持批量提示词、负面提示词、DDPM 和 DDIM 采样，以及可选的 VAE 解码。[中文条纹示例](examples/text_to_image.jl)从头训练一个小型像素空间模型，并把结果保存成 PNG。

[扩散模型](notes/episodes/episode14_diffusion_models/README.md) 支持训练时间条件 U-Net 和类别条件 DiT，可选择噪声、干净样本或速度作为预测目标。[CPU 示例](examples/diffusion.jl)演示像素空间的完整 DDPM 采样，以及 VAE 潜空间中带无分类器引导的 DDIM 跳步采样。

[潜变量模型](notes/episodes/episode13_latent_models/README.md) 支持普通自编码器、VAE 和 VQ-VAE。全连接模型处理特征向量，卷积模型保留图像的二维空间结构。[CPU 训练示例](examples/autoencoders.jl) 展示连续潜变量采样、扩散加噪和离散码本编号的编码与解码。

[Vision Transformer（ViT）](notes/episodes/episode12_vision_transformers/chapter171_vision_transformer.md) 支持从像素训练图像分类器，也可以输出整图和逐块特征。[CPU 示例](examples/vision_transformer.jl) 使用合成条纹图片，无需下载数据或预训练权重。

同一张图或同一段视频可以[准备一次，多次提问](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter169_qwen3_vl_prepared_media.md)。`Qwen3VLPreparedMedia` 保留视觉塔合并后的特征和时间戳。批量提问时只对新增媒体做视觉前向，每条会话也可单独设置停止词元。

[Julia 单目标跟踪器](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter170_qwen3_vl_real_tracking.md)用首帧标注校准尺寸，逐帧接收检测框。两段实拍视频的 8 组归档结果共含 248 个评测帧，六种方法的预测框和评分均与 Python 重放一致。

[Qwen3-VL 视频预处理与批量生成](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter168_qwen3_vl_video_preprocessing.md)支持按会话设置 `max_new_tokens=[8, 32]`。在 128 帧、96×128 的 CPU 合成输入上，预处理累计分配从 117.0 MiB 降至 18.0 MiB，输出字节一致。[实拍框离线重放](notes/qwen3_vl_real_video_replay.md)可在没有模型权重的机器上比较六种处理方法。

[语义记忆检索](notes/cpu_generation_memory.md)支持用 `min_score` 过滤低分结果。多查询排序共用最多 `2 × top_k` 个文档索引。10,000 篇文档、8 条查询、每条返回 64 项的 CPU 实验中，累计分配减少约 90%。

[双目标短时遮挡](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter166_qwen3_vl_occlusion.md)在三段固定尺度的合成视频中正确恢复 6 次身份，第四段连续缺失过长时拒绝输出。面积过滤需要显式启用。[实拍逐帧定位](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter167_qwen3_vl_real_video.md)使用 David 和 FaceOcc2 各 32 帧。输入放大两倍后 BF16 定位框的平均交并比从 0.343 提升到 0.493，中心误差在 20 像素以内的帧数从 54 降至 49。

Qwen3-VL 可显式启用 [Float32 视觉塔与 BF16 文本解码](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter164_qwen3_vl_precision.md)。双图 128 步对照中，相对 CPU Float32 的平均绝对误差降低 36.4%，选出的 token 保持一致。默认仍要求两塔同精度。

[双目标视频跟踪](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter165_qwen3_vl_multi_motion.md)在四段合成视频中定位两个可见的同色方块。126/128 帧首次返回两个有效框，两帧经复核恢复。独立评分匹配 52 次折返，没有身份互换。后续遮挡和实拍评估见第 166–167 章。

Qwen3-VL 新增[相邻帧配对](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter162_qwen3_vl_frame_pairs.md)。在八段合成视频、两档帧预算的计数实验中，正确数从 8/16 提高到 16/16。可在视频消息项设置 `frame_sampling=:adjacent_pairs`，默认仍为 `:uniform`。[单目标定位和折返检测](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter163_qwen3_vl_motion.md)在四段合成视频上匹配 23 次折返。直接视频描述仍未完整说明折返。

[128 步 BF16 独立对照](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter161_qwen3_vl_bf16_long.md)中，128 帧视频的全部输出 token 与 Transformers 一致，双图在第 38 步首次分叉。同前缀下共 254/256 步首选相同。

Qwen3-VL 批量生成现在支持[预分配 K/V 跨请求复用](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter159_qwen3_vl_batch_static.md)和[可重放采样](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter160_qwen3_vl_batch_sampling.md)。三条聊天各生成 32 枚 token 的实测中，复用缓存减少了 3.03 GB（Float32）和 1.51 GB（BF16）的累计 GPU 分配。用[中文示例](examples/qwen3_vl_batch.jl)可将一个视频及其首帧作为两个独立问题合批推理。

Qwen3-VL-2B-Instruct 已在 DSW 上通过[长视频和双图缓存复用](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter157_qwen3_vl_long_video.md)与[不等长批量生成](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter158_qwen3_vl_batch.md)验收。128 帧视频的输入共 1,341 个 token。新接口 `generate_hf_qwen3_vl_batch` 可在同一批处理图像、视频与混合会话，Float32 输出与独立 Transformers 单条参考的 24 枚 token 全部一致。

[语义记忆支持分批建库与多查询检索](#分批建库与多查询检索)。本轮继续优化 CPU 贪心与采样选词、Qwen3 / GPT-2 / Flint / Ripple 分词、训练窗口统计与智能体日志加载。[CPU 分配量对照和复现步骤](notes/cpu_generation_memory.md)使用小型分词器和合成输入，无需 GPU 或模型权重。

已接入 [Inkling 2 Mini](#inkling-2-mini)，支持加载官方 NVFP4 和 MXFP8 权重并在 Julia 中完成文本和图像到文本推理。

G1 运控代码、仿真脚本与评测记录已迁至同级仓库 `ReproduceEverything/motion`，使用独立的 Julia 包 `MotionControl`。

已完成 [Ricursive Ripple-65B Preview 完整接入与实测](notes/ripple.md)：全部 65B 原始权重核验、完整 Float32 数学参考对齐、32.76GiB INT4 运行包、显存预算加载和原生 packed INT4 CUDA 解码。1,057-token 参考最大 logits 误差为 `3.51e-4`；当前共享 GPU、12GiB 权重常驻配置下，96-token decode 实测 `0.727 token/s`，数学、Python 函数、中文及默认 CLI smoke 通过。

DLC 单节点 8 卡 BF16 TP8 的历史短请求基准为 **2.48 → 6.15 token/s（2.48×）**。128Ki pilot 与 v14 原生长测共同完成 128Ki、256Ki、512Ki、1Mi 功能验收，公开已验证上限为 1,048,576 tokens；当前 HTTP v15 与 installed Lumen 接口验收通过。用 `lumen --model ripple --file /path/to/document.txt`，当前连接与预算以 [部署收据](configs/deployment/ripple_tp8/deployment.json) 和 `lumen --status` 为准，详见 [Ripple 说明](notes/ripple.md)。

**阶段判断：Qwen3 dense family 真实权重 parity 与 BF16 GPU 推理全闭环，Qwen3-Embedding-0.6B 与最小 dense exact semantic memory 也已完成真实 BF16 parity；RTX 4090 D 上的 dense 容量上限仍是已实证生成的 14B mixed RTN，日常部署选择 Qwen3-8B BF16。原始 Qwen3-30B-A3B 现已具备 40K-capacity BF16 GPU resident/offload session、global/layer-balanced device expert cache、scalar 与 grouped WMMA 直接消费分散 BF16 cache matrices 的 generation-safe CUDA dispatch，以及经过 storage I/O 验证的当前层 bounded parallel miss reads。grouped-scattered 对相同 grouped 数值契约逐位一致，2/32-token request 相对 active-3D materialization 加速 `10.745× / 6.103×`。Qwen3-VL-2B-Instruct 已从双 registry 资产契约、raw image fast processor、content-list chat、vision tower、main/DeepStack visual injection、三轴 mRoPE 和完整 decoder prefill，继续闭合到 dynamic KV baseline、bounded preallocated static KV、单 token decode、可 reset request state 与 greedy image-to-text generation；真实 Float32 RTX 4090 D 上 static/dynamic 的四阶段有效 K/V 与 logits bitwise 一致，并保持 Transformers reference 的 token/text strict gate，32-token static 对照减少 `624,820,224` GPU allocated bytes。智能体侧已具备工具、跨请求持久记忆、由环境终态评分并可联合 replay 的 observation/action 闭环，以及 clean successful 环境事件的显式写回、fresh-load exact-spec 检索和无反馈后续执行。**

Chapter 01—167 均已 Closed，第 168–189 章通过 CPU 验证。Episode 06/07/08/09/11 已 Closed，Episode 10、12、13、14、15、16 和 17 保持 Open。截至第 167 章，DSW 全仓通过 42,444 项，2 项按配置跳过。真实权重与 CUDA 的 Episode 09/10 专项通过 8,445 项。
- [`Chapter 150 — Adapter-Agnostic 动作安全契约`](notes/episodes/episode08_environment_action_loop/chapter150_adapter_action_safety.md)（Closed，2026-11-25）：为任意 `AbstractAgentEnvironment` 提供超时控制、执行失败确定性分类、手动/外部联锁 e-stop、有界幂等执行与离线可验证审计日志，Episode 08 回归 `379/379` 通过，Episode 08 正式 Closed。
- [`Chapter 151 — Qwen3-VL 多帧视频理解与图文混合生成`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter151_qwen3_vl_video.md)（Closed，2026-11-25）：补齐 Qwen3-VL 多帧视频预处理、时间戳占位符展开、视频/图文混合 3D mRoPE 与 cache/复用生成；真实 `Qwen3-VL-2B-Instruct` 在 Blackwell GPU 上对照 Transformers 4.57.6 实现像素误差 `0.0`、Float32 8/8 greedy token exact（最大 logits 误差 `3.7670e-5`）与 BF16 dynamic/static/reuse 逐位一致。
- [`Chapter 152 — Qwen3-VL 视频容器解码、采样生成与图文混合 Static Cache 复用`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter152_qwen3_vl_video_container.md)（Closed，2026-11-25）：新增本地视频容器解复用与官方均匀帧采样（`ffmpeg`/`ffprobe` + `FFMPEG_jll` 自动回退与字节预算门禁）；真实 `Qwen3-VL-2B-Instruct` Blackwell GPU 在 Float32/BF16 下各以单块 `capacity=256` 静态缓存连续完成单图 / 8 帧 MP4 greedy / 8 帧 MP4 可重放采样 / 图文混合 / 16 帧 MP4 五轮请求，56 块 K/V 指针身份不变且与 dynamic 逐位一致。
- [`Chapter 153 — 具身多模态 VLA 安全闭环`](notes/episodes/episode11_embodied_multimodal_agent/chapter153_embodied_vla_loop.md)（Closed，2026-11-25，新开 [Episode 11](notes/episodes/episode11_embodied_multimodal_agent/README.md)）：打通 `VisualAgentObservation`、连续 2D 平面机器人环境 `Kinematic2DEnvironment`、Chapter 150 安全工具包装、`:image`/`:video` 闭环、clean-success-only 记忆写回与离线完整性审计；离线 CPU `39/39` 通过，真实 `Qwen3-VL-2B-Instruct` Blackwell GPU 完成视觉感知、实时 `:video` 工具调用与安全拦截审计 smoke。
- [`Chapter 154 — MuJoCo 相机与动作 IPC`](notes/episodes/episode11_embodied_multimodal_agent/chapter154_mujoco_visual_ipc.md) 接入真实 MuJoCo 物理和 RGB 相机。仅读取相机的基准策略在三个目标布局上完成 6/6 图像与视频回合，并验证了外部联锁、幂等执行、超时隔离和审计。
- [`Chapter 155 — Qwen3-VL 相机定位与标定控制`](notes/episodes/episode11_embodied_multimodal_agent/chapter155_vlm_grounded_reach.md) 通过目标框与标定换算执行安全动作。Blackwell 实测原布局 3/3、固定留出布局 6/6。
- [Chapter 156 — MuJoCo 接触推物与双任务验收](notes/episodes/episode11_embodied_multimodal_agent/chapter156_mujoco_contact_push.md) 完成无驱动圆盘接触推物。Blackwell 上的视觉闭环实测末端到达 9/9、接触推物 3/3，Episode 11 完成固定仿真布局验收。
- [Ripple 原生 Blackwell NVFP4 / 实时 SSE 流式 / Console Tool Calls](notes/ripple.md)（2026-11-25）：新增 `prepare_ripple_nvfp4`、`parse_ripple_tool_calls`、实时 TCP SSE 流式、job 增量游标及 Console Router → `ripple_worker` 端到端流式与结构化工具调用转发；Blackwell 上 Ripple-65B 投影几何微基准（合成权重）实证 NVFP4 `:token` 在 decode 相对 BF16 加速 `1.82×–2.60×`、prefill 加速 `2.04×–3.54×`（cosine `0.9909–0.9911`）；Ripple `281/281`、console `65/65`、Lumen `51/51` 全部通过。

[`Chapter 46 — Qwen3-VL bounded static KV cache 与可复用 generation state`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter46_qwen3_vl_static_cache.md) 在 Chapter 45 dynamic correctness baseline 上预分配 `(head_dim, kv_heads, capacity, batch)` storage，prefill/decode/reset 全程保持 cache 与每层 K/V array identity，容量满时 fail closed。低层 `capacity` 必填；高层 `cache=:static` 只推导本次 prompt/generation 所需容量，不会默认分配官方最大 context。tiny oracle 三路全四层有效 K/V、hidden/logits 与 greedy `[8,8,8]` 一致；真实 RTX 4090 D Float32 的 56 个 buffers 保持 object/device-pointer identity，四阶段 static/dynamic K/V 与 logits bitwise 一致。32-token 对照的 GPU allocated bytes 从 `4,270,103,300` 降到 `3,645,283,076`，但后者也证明整条 decode 仍非零分配；Episode 10 因此保持 Open。

[`Chapter 47 — Qwen3-VL 长生成 allocation profile 与 decoder workspace 归因`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter47_qwen3_vl_long_generation_profile.md) 已建立数值透明的 internal stage runner、HF Float32/CPU 流式 256-token oracle 和真实 BF16 benchmark。2026-10-08 两个独立进程导出的 256-token oracle 逐字节相同，SHA256 为 `72461330a8c5a0e74e7489abfdd481223aeb47d6c161fdc12dc0048e82690140`，前四枚仍是 `[1987, 2169, 375, 265]`。RTX 4090 D 上 BF16 static 256-token warmup 在 generated step 79 与该 oracle 分叉。同前缀拆分里，LifeAI Float32 CUDA 79/79 argmax 与 HF 相同，BF16 把 step 79 的 `25.939213 / 25.889927` 落成 `26 / 25.875` 后选中 runner-up。Teacher-forced 正确前缀上 Float32 是 256/256，BF16 另有 step 95 的 `28.375` 平局。一次非验收 profile 曾把 position `107 / 203 / 331` 的最后一步归因闭合，`kv_write` 为 0，dominant stage 是 `attention`。复用后 attention 在这三个 position 上都是 `7,168` bytes，整步合计都是 `10,563,721` bytes；最大头变成不随 position 增长的 `mlp_activation`。三次 repeat 里 32-token prefix 与 HF exact，128/256 在 step 70 分叉。Chapter 47 于 2026-10-08 Closed。最终 logits 没有升成 Float32，也不声称 BF16 strict parity。

[`Chapter 48 — Qwen3-VL decode mlp_activation 常量分配`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter48_qwen3_vl_mlp_activation.md) 核对了融合 SiLU 乘积留下的 5 个 `(6144, 1, 1)` 数组：3 个 Float32 与 2 个 BF16，每层 `98,304` bytes，28 层 `2,752,512` bytes、`140` 次分配。BF16 单 token decode 现在按 `intermediate_size` 预分配这块 scratch，28 层共用，reset 保留 storage；prefill 和 Float32 不创建它。同进程乘积与原表达式逐位一致，复用调用是 `0` GPU bytes。2026-10-08 一次 repeat 的重测 SHA256 为 `4aa2057607d940a12901bb3d71f8498a9fff1c6d548e597d07c8d7c3a22906de`。position `107 / 203 / 331` 的 `mlp_activation` 都是 `0`，整步都是 `7,811,209` bytes、`3,628` 次分配，没有新的线性头。最大常量 stage 变成 `qk_rope` 的 `2,265,088` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉。Chapter 48 于 2026-10-08 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 49 — Qwen3-VL decode qk_rope 常量分配`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter49_qwen3_vl_qk_rope.md) 拆开了单次 `_bf16a_apply_rope`：Q 是 `53,760` bytes、`19` 次分配，K 是 `27,136` bytes、`19` 次分配，合计每层 `80,896 / 38`。BF16 单 token decode 现在把同一串 half 切片、Float32 提升和 BF16 舍入写进按 query heads 预分配的 scratch，28 层共用，K 使用 head 前缀，Q/K 输出保持两块，reset 保留 storage。prefill、Float32 和多 token 仍走原来的共享函数。同进程结果逐位一致，复用调用是 `0` GPU bytes，驻留 scratch 是 `37,376` bytes。2026-10-08 一次 repeat 的重测 SHA256 为 `d8726e41c1171fe42b823254bb0ccb3fde40baf547c700dd87bda228f0c398d8`。position `107 / 203 / 331` 的 `qk_rope` 都是 `0`，整步都是 `5,546,121` bytes、`2,564` 次分配，没有新的线性头。最大常量 stage 变成 `qk_norm` 的 `1,066,240` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉。Chapter 49 于 2026-10-08 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 50 — Qwen3-VL decode qk_norm 常量分配`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter50_qwen3_vl_qk_norm.md) 拆开了单次 Q/K RMSNorm：Q 是 `25,216` bytes、`7` 次分配，K 是 `12,864` bytes、`7` 次分配，合计每层 `38,080 / 14`。BF16 单 token decode 用 `sum!(abs2, dest, x)` 和预分配 broadcast 重放同一串舍入，28 层共用，K 使用 head 前缀，Q/K 输出保持两块。prefill 和 Float32 仍走原来的 RMSNorm。同进程结果逐位一致，复用调用是 `0` GPU bytes，驻留 scratch 是 `27,200` bytes。2026-10-08 一次 repeat 的重测 SHA256 为 `8f415d759aca2cf27a402c484c2c6c2c0a06624a25c64bceb6f74681f25afdad`。position `107 / 203 / 331` 的 `qk_norm` 都是 `0`，整步都是 `4,479,881` bytes、`2,172` 次分配，没有新的线性头。最大并列常量阶段是 `pre_attention_norm` 和 `post_attention_norm`，各 `918,176` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉。Chapter 50 于 2026-10-08 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 59 — Qwen3-VL decode gemmEx 的持久 alpha/beta`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter59_qwen3_vl_gemm_scalar.md) 没有改用 Chapter 58 否决的 strided GEMM。per-head 顺序保持不变，同一条 `cublasGemmEx` 改用进程内持久的 device alpha/beta。2026-10-08 一次 repeat 的重测 SHA256 为 `c0bdb3d4fa6427bce41d8f42a95f075ec6c53331c10eed1d00a2aa5014a6298c`。position `107 / 203 / 331` 的最后一步都是 `1,168` bytes、`59` 次分配。`attention`、`qkv_projection`、`mlp_gate_up_projection`、两处 residual 和 `vocab_logits` 都是 `0`。最大并列阶段是 `pre_attention_norm` 和 `post_attention_norm`，各 `448` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 59 于 2026-10-08 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 60 — Qwen3-VL decode hidden RMSNorm partial`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter60_qwen3_vl_norm_partial.md) 复用 CUDA `sum!` 在归约长度 `2048` 上的多 block partial。launch configuration 不变，完整 hidden RMSNorm 仍与 `_bf16a_rmsnorm` 逐位一致。2026-10-08 一次 repeat 的重测 SHA256 为 `b9e6d0ab4331d689d448ff8d03b7714d283c0553454f37f89b37abb43276361e`。position `107 / 203 / 331` 的最后一步都是 `256` bytes、`2` 次分配。三处 hidden norm 都是 `0`。只剩 `mrope_prepare`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 60 于 2026-10-08 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 61 — Qwen3-VL decode mRoPE cos/sin 表`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter61_qwen3_vl_mrope.md) 把单 token host 频率照原式计算，两张 `(64, 1, 1)` BF16 cos/sin 写进 `256` byte scratch。2026-10-08 一次 repeat 的重测 SHA256 为 `8411b055efea353da282dc295558b5db99b6d088b7814a62673ce54ecc7d46b9`。position `107 / 203 / 331` 的最后一步都是 `0` bytes、`0` 次分配。256-token 生成只有第一次 decode 分配 `2,018,180` bytes、`56` 次，那是按 capacity 创建 scratch。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 61 于 2026-10-08 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 67 — Qwen3-VL decode MLP SiLU 合成 kernel`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter67_qwen3_vl_fused_mlp.md) 和 Chapter 62—66 一起，把 cache 重叠判断以及 RoPE、QK norm、hidden norm、residual、SiLU 的元素广播收成 kernel。2026-10-09 一次 repeat 的重测 SHA256 为 `ebf007aafe96f34972d45a8429899acdcfd8781468e4f9b24611396ec9ab8b4a`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 分配从 `7,586,128` bytes 降到 `2,168,720`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 62—67 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 69 — Qwen3-VL decode attention softmax 元素 kernel`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter69_qwen3_vl_softmax_kernel.md) 把 scale、exp、weight 三条广播收成 kernel，`maximum!` 和 `sum!` 留在原处。sequence `1 / 80 / 330 / 331` 的 2048 个 attention 输出与广播路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `1d463083013c0076f62032731f14a02129e0eaced160ee09e4cdb87e79a5d638`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 分配从 `2,168,720` 降到 `1,817,040`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 69 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 70 — Qwen3-VL decode attention permute kernel`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter70_qwen3_vl_permute_kernel.md) 把 query、K/V、weight 和 context 的置换收成下标相同的拷贝 kernel。sequence `1 / 80 / 330 / 331` 的 attention 输出、query 和整段 K/V 与 `permutedims!` 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `269aa7775f10056a8abe10a70f0180288db4b995b862e07a2f00761903e8244f`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `1,422,800` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 70 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 71 — Qwen3-VL decode QK RMSNorm 的准备`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter71_qwen3_vl_qk_prepare.md) 把 QK 的升精度收成 kernel，除以 `head_dim` 写进原来的归一化 kernel，`sum!` 改走缓存的同一条归约。query `2,048` 与 key `1,024` 个元素和改前的 GPU 路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `ab40b3fee9c35b43385c32d5c70dbffff01f44ccfc548b76cd2ceac1bd8d1da6`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `1,126,224` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 71 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 72 — Qwen3-VL decode cublasGemmEx 的启动对象`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter72_qwen3_vl_gemm_launch.md) 仍调用同一条 `cublasGemmEx`，但 device 地址、handle、alpha/beta 和 BF16 数据类型不再每次重建。稠密调用是 `16` bytes，短序列 head 切片是 `80` bytes，都与原来的 GEMM 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `33a5f3d04f0bdc2cf405358585cec60a26607e0fe259453f331ca9452b36c355`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 是 `873,104` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 72 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 73 — Qwen3-VL decode hidden RMSNorm 的准备`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter73_qwen3_vl_hidden_prepare.md) 把 hidden RMSNorm 的升精度收成 kernel，除以 `hidden_size` 写进原来的归一化 kernel。`2,048` 个元素与改前的 GPU 路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `aa375cd1d1ea25041f1bf50259838af4c0f176253c77b90b4a6d794d34861fa0`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `677,920` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 73 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 74 — Qwen3-VL decode attention maximum`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter74_qwen3_vl_attention_max.md) 用逐 head 顺序扫描替换 attention 的 `maximum!`。sequence `1 / 80 / 330 / 331` 的 16 个最大值逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `030d937ac838355235bed889beac2720c496a1707b6e0db364a06421e6c28d2a`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 是 `617,440` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 74 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 75 — Qwen3-VL decode per-head GEMM 的指针偏移`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter75_qwen3_vl_batched_pointer.md) 用 `(index - 1) * stride(3)` 代替每头 GEMM 的 `view`。sequence `1 / 80 / 331` 的 score 和 context 与逐头路径逐位一致。8 头一次从 `768` bytes 降到 `128`。2026-10-09 一次 repeat 的重测 SHA256 为 `8cfa7b7f67eb1f0c241b751d6a047a68c997e1e25db81a7d58143eca6485beae`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 是 `581,600` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 75 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 76 — Qwen3-VL decode abs2 归约计划的具体类型`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter76_qwen3_vl_abs2_plan.md) 让缓存的 `sum!(abs2)` 计划带上具体字段类型，kernel 和 launch configuration 不变。query、key 前缀和 hidden 长度 `2048` 都与 `sum!` 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `7aad1e4a7a720fe31136200fd016125e0ed48d002e073b62ed4e16f1060d6fd1`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `513,152` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 76 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 77 — Qwen3-VL decode 单 token K/V 写入`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter77_qwen3_vl_kv_write.md) 把单 token 的 K/V `copyto!` 换成拷贝 kernel。index `1 / 80 / 331` 的整段 cache 与 `copyto!` 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `20917f6fd9f56e3f2cfa8752c14f857d7d72ad99268c35ac6dc16a17347fc792`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 是 `441,024` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 77 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 78 — Qwen3-VL decode attention softmax 分母`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter78_qwen3_vl_attention_sum.md) 在 `sum!` 仍是单 block 时改走同一条 warp 树。sequence `1:331` 的 16 个分母逐位一致。更长的多 block 归约仍走 `sum!`。2026-10-09 一次 repeat 的重测 SHA256 为 `ea2340ed9ab2231f79a1e93490d72c2cd17b5411e51b8a2f2dda00c93aed0290`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `424,896` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 78 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 79 — Qwen3-VL decode QK abs2 的具体引用`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter79_qwen3_vl_qk_abs2_ref.md) 把 Q/K 的单 block abs2 计划放进具体 `Ref`。query 与 key 都和 `sum!(abs2)` 逐位一致。hidden 的多 block 归约仍走原来的字典。2026-10-09 一次 repeat 的重测 SHA256 为 `10da9cdb7e18588ce9431f3a8dcc9b719a9062ea12d53cb107304f1d4396fcc2`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `415,936` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 79 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 80 — Qwen3-VL decode QK scale 的 reshape`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter80_qwen3_vl_qk_scale.md) 复用 Q/K 长度 `128` 的 scale reshape。归一化输出与每次现做的 reshape 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `9105965aca4d2c296b5f41b34f4820af00a60ee277153fb38db3dc0ed129fb50`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `415,744` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 80 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 81 — Qwen3-VL decode hidden abs2 的尾部归约`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter81_qwen3_vl_hidden_tail.md) 把 hidden abs2 的 4 块尾部换成与 `sum!` 相同的 warp 树。整段归约仍和 `sum!(abs2)` 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `73e26bcfc57fea24cd2ba006b1aa51fe2ca5b245bb73f00c32766f6151dd9721`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `394,768` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 81 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 82 — Qwen3-VL decode K/V 的同一次拷贝`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter82_qwen3_vl_kv_pair.md) 把 K/V 拷进 attention scratch 的两次 kernel，以及单 token 写回 cache 的两次 kernel，各收成一次启动。整段 K/V 与原来的路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `adbfdda29a4aa59a751cd48f5547822b8d21fd947225efdd5b28225a68e9da6c`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `388,496` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 82 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 83 — Qwen3-VL decode Q/K RoPE 的同一次启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter83_qwen3_vl_rope_pair.md) 把 Q 和 K 的 RoPE 收成一次启动。输出与两次单张量 kernel 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `39f8c6ab8f0320a24c27c7f5af400ea98c45322fe91282be5893fbc96ca80fad`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `384,464` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 83 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 84 — Qwen3-VL decode attention 的准备启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter84_qwen3_vl_attn_prepare.md) 把 query 载入和 K/V 拷贝收成一次启动。sequence `1 / 80 / 331` 与原来的两次 kernel 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `fe36b8825d6582c932c9bf264db617d04a1276bff0210987320c78f001d54a35`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `381,328` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 84 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 85 — Qwen3-VL decode attention weight 的置换`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter85_qwen3_vl_weight_perm.md) 把 softmax 权重和把它置换到 `(token, group, head)` 收成一次启动。sequence `1 / 80 / 331` 的整段权重和置换结果与原来的两次 kernel 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `922a55bc3533657cc5a09278239cd6e64d20c443147215edd441ab69b58fcda7`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `377,744` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 85 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 86 — Qwen3-VL decode QK RMSNorm 的同一次启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter86_qwen3_vl_qk_fused.md) 把 Q 和 K 的 RMSNorm 按共享 scratch 的顺序收成一次启动。输出和 `mean_square` 与两条单张量路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `1f6e990c7b7e060edd280755d60ff385279370538e3f81a038e71eeaa78d9f3c`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `365,648` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 86 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 87 — Qwen3-VL decode attention softmax 的同一次启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter87_qwen3_vl_softmax.md) 把 scale、max、exp、sum 和权重置换按原顺序收成一次启动。sequence `1 / 80 / 330 / 331` 与五次 kernel 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `9d41f7461c0387d88d2333f6c9184108380140695af958ca2c6940af7673c331`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `344,144` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 87 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 88 — Qwen3-VL decode mRoPE 频率表`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter88_qwen3_vl_mrope_tables.md) 复用 inv frequency 和 host 上的 cos/sin 缓冲。coordinate `0 / 1 / 76 / 100 / 331 / 10000` 与原来的频率函数逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `9d3a146875250b9dcfa4ded7b7c617620903cd20f21279d71973660b0a9965f5`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `342,672` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 88 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 89 — Qwen3-VL decode 单 token GEMM`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter89_qwen3_vl_gemm_token.md) 让单 token 的 `cublasGemmEx` 直接使用 `(out, 1, 1)` 和 `(in, 1, 1)` 的 stride。四个形状与 reshape 路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `4c20846e26ec45e49530b9e5568a7f0f75f15741a84154ac5834030cd1d896a6`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `312,208` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 89 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 90 — Qwen3-VL decode hidden RMSNorm 的两次 kernel`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter90_qwen3_vl_hidden_fused.md) 在 abs2 计划仍是 4×576 时，把长度 `2048` 的 hidden RMSNorm 收成两次 kernel。四组随机输入的 output 和 `mean_square` 与原来的路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `5cea2add288724b3126c025c3ca3f0ca05352ea5d6f387288516a292d77f6ccf`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `297,952` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 90 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 91 — Qwen3-VL decode attention softmax 的启动对象`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter91_qwen3_vl_softmax_launch.md) 把编译好的 softmax kernel 留在具体 `Ref` 里，成功时返回 `Bool`。sequence `1 / 2 / 31 / 32 / 33 / 80 / 330 / 331` 与五次 kernel 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `00534ab94c2fa492f615082b041b007f042cf72e0f907bb2a5f19ec8d0d4ea09`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `288,544` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 91 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 92 — Qwen3-VL decode cublasGemmEx 的 context`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter92_qwen3_vl_gemm_context.md) 让同一条 `cublasGemmEx` 不再每次查询当前 context。矩阵乘、转置和 8 头 batched mul 与原来的包装逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `5ca785fc6469ce8cd9abc963e9a7a362126eb2f01bf3fb490e5bcf272ab708e3`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `278,224` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 92 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 93 — Qwen3-VL decode attention query 的 reshape`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter93_qwen3_vl_query_matrix.md) 复用共享 scratch 上 `(groups, head_dim, kv_heads)` 的 query 矩阵。sequence `1 / 80 / 331` 与原来的载入加拷贝逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `5337c63eef2bf9bfaacdd1929ee173744b7acc6cfac967f87310299341895fca`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `275,536` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 93 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 94 — Qwen3-VL decode hidden RMSNorm 的一次启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter94_qwen3_vl_hidden_single.md) 在 abs2 计划仍是 4×576 时，把长度 `2048` 的 hidden RMSNorm 收成一次启动。六组随机输入的 output 和 `mean_square` 与 `sum!(abs2)` 路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `9e122b995b02a9c2d85b6b1ae67491aa8ea541adb581160493d00d30f398bd10`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `266,416` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 94 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 95 — Qwen3-VL decode attention softmax 的直接启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter95_qwen3_vl_softmax_raw.md) 把 softmax 参数留在具体盒子里，直接调用 `cuLaunchKernel`。sequence `1 / 2 / 31 / 32 / 33 / 80 / 330 / 331` 与五次 kernel 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `c1f8e35ac1c364dd29d19c2814e1198406e3133fee7cec71d215bdea99463d9b`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `260,144` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 95 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 96 — Qwen3-VL decode attention 准备和写回的直接启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter96_qwen3_vl_attn_raw.md) 把 attention 准备和 context 写回的参数留在具体盒子里，直接调用 `cuLaunchKernel`。sequence `1 / 2 / 31 / 32 / 33 / 80 / 330 / 331` 与原来的路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `24cd654c35811cc9375573995687bbfc47fb207237a28d2b9b1d7d8f0b616896`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `250,288` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 96 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 97 — Qwen3-VL decode hidden RMSNorm 的直接启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter97_qwen3_vl_hidden_raw.md) 把长度 `2048` 的 hidden RMSNorm 参数留在具体盒子里，直接调用 `cuLaunchKernel`。四组 scale 的 output 和 `mean_square` 与 `sum!(abs2)` 路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `dc1a6db24f75ade00da6e847ca52996b11d3770537823b755cf2519003ab08db`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `240,256` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 97 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 98 — Qwen3-VL decode residual 加法的直接启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter98_qwen3_vl_residual_raw.md) 把 residual 加法的参数留在具体盒子里，直接调用 `cuLaunchKernel`。两组输入与 `BFloat16(Float32(residual) + Float32(projected))` 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `3db90548a5f9e730f543a5db2dd4885817d8b325d2b198407a090d404c3a9d2b`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `231,296` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 98 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 99 — Qwen3-VL decode QKV 的 reshape`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter99_qwen3_vl_qkv_matrix.md) 复用共享 scratch 上 query、key、value 的 `(head_dim, heads, 1, 1)` 矩阵。两组输入与每次现做的 reshape 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `e1f0049928c88d1aa76b452ac8ca9400266bbd526717d9218eb572384036f1bf`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `223,232` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 99 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 100 — Qwen3-VL decode QK RMSNorm 的直接启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter100_qwen3_vl_qk_raw.md) 把 QK RMSNorm 的参数留在具体盒子里，直接调用 `cuLaunchKernel`，并把每层 scale 的 reshape 留住。四组 scale 的 query、key 和 `mean_square` 与两条单张量路径逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `cc01142c0d717ac61f2e769e90e88ff6f0a6c41a34311fdd33833c0e8ef1e84d`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `211,776` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 100 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 101 — Qwen3-VL decode QK RoPE 的直接启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter101_qwen3_vl_rope_raw.md) 把 Q/K RoPE 的参数留在具体盒子里，直接调用 `cuLaunchKernel`。三组 cos/sin 的输出与两条单张量 kernel 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `4eb335b744abf30c86693f3faf560c4d6d45b6a4908ac878d414d67bc37fb104`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `205,952` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 101 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 102 — Qwen3-VL decode K/V 写入的直接启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter102_qwen3_vl_kv_raw.md) 把单 token K/V 写入的参数留在具体盒子里，直接调用 `cuLaunchKernel`。index `1 / 80 / 331` 的整段 cache 与 `copyto!` 逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `545067cbab352dc90671bfa184b221e01c9b51c7cebdd18154a3894459992cc2`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `201,024` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 102 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 103 — Qwen3-VL decode MLP SiLU 的直接启动`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter103_qwen3_vl_mlp_raw.md) 把 SiLU 乘积的参数留在具体盒子里，直接调用 `cuLaunchKernel`。两组输入与原来的舍入公式逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `7b293b12258a3be217777064f9d1b4ad2d3e534c03ff2fb05a952eb0c7d8d576`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `196,544` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 103 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 104 — Qwen3-VL decode stage 不再包闭包`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter104_qwen3_vl_stage_inline.md) 在没有 profiler 时直接执行 stage 表达式。有 runner 时仍把同一个表达式交给 profiler。2026-10-09 一次 repeat 的重测 SHA256 为 `942e68a633d89d896a587e7c7786f03da1a293ef0da916df20f0cf35e2e9e125`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `129,600` bytes，`107 / 203` 是 `129,616` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 104 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 105 — Qwen3-VL decode 单 token 层走热路径`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter105_qwen3_vl_decode_block.md) 在没有 profiler 时让 BF16 单 token 层只走热路径。有 profiler 时仍走原来的 stage 函数。专用一层的 hidden、K、V 与原来的 stage 函数逐位一致。2026-10-09 一次 repeat 的重测 SHA256 为 `414590cfcf94ced3dd4d15f83cdd5a392e8bd584d07e2d4f52d6dc516c894135`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `22,080` bytes，`107 / 203` 是 `22,096` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 105 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 106 — Qwen3-VL decode 28 层一次调用`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter106_qwen3_vl_decode_layers.md) 把 28 层热路径收进一个具体类型的函数，大函数只调用一次。层内计算与 Chapter 105 相同。2026-10-09 一次 repeat 的重测 SHA256 为 `8e06c526e0bd0c6a12572979034dccd8c0a38475d10a525411b5c1dab547bb6b`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `16,768` bytes，`107 / 203` 是 `16,784` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 106 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 107 — Qwen3-VL decode 复用 cache 重叠检查`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter107_qwen3_vl_seen_storage.md) 把每步两次重建的 storage 列表留在 cache 上，清空后继续做原来的重叠检查。2026-10-09 一次 repeat 的重测 SHA256 为 `0e9e3ec5332667677e006ddda68de743ff39071effd1bdcdae4624ad7eae3273`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `13,344` bytes，`107 / 203` 是 `13,360` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 107 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 108 — Qwen3-VL decode 不再拷贝整份参数`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter108_qwen3_vl_decode_pack.md) 把 blocks、embedding、final norm 和 spec 留在 cache 上的可变包装里。稳态的 28 层调用传这个包装。2026-10-09 一次 repeat 的重测 SHA256 为 `192477eaa948f93a095264f64205930cbaa87b75f8570e9eee22c25256b4f22b`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `10,272` bytes，`107 / 203` 是 `10,288` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 108 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 109 — Qwen3-VL 长生成计时不再捕获参数`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter109_qwen3_vl_time_decode.md) 把长生成的 decode 计时放进小函数。参数先作为参数传进去，再计时同一次 decode。2026-10-09 一次 repeat 的重测 SHA256 为 `d82e5e953538c6d1631e09ac9bfe887325439f4055831627371c1378dbfa74aa`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `7,200` bytes，`107 / 203` 是 `7,216` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 109 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 110 — Qwen3-VL decode token embedding 直接拷贝`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter110_qwen3_vl_embedding_copy.md) 用一次 kernel 抄 embedding 的连续列。CPU 数组仍走原来的广播。2026-10-09 一次 repeat 的重测 SHA256 为 `ddd117e0443de28401032c581f353bfcdf8f983894b3a2a42ec2d01a5bb3655b`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `5,344` bytes，`107 / 203` 是 `5,360` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 110 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 111 — Qwen3-VL decode mRoPE 不再传递整个 spec`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter111_qwen3_vl_mrope_fields.md) 让 mRoPE 只接收 `head_dim`、`rope_theta` 和 `mrope_section`。频率公式没有变。2026-10-09 一次 repeat 的重测 SHA256 为 `a0cd3dc851bc37e61cf7e6d978514651fbcf51ae340b3e91ee461bc5d1f6778d`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `5,248` bytes，`107 / 203` 是 `5,264` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 111 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 112 — Qwen3-VL decode 复用具体 scratch`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter112_qwen3_vl_decode_ready.md) 在第一步 BF16 decode 之后把 scratch 留在具体类型的包装里。后面的步不再走 ensure。2026-10-09 一次 repeat 的重测 SHA256 为 `232a29ef3afb41f19c443d3aa2a5006cf13691c8e232afb609ea7b2422ed644d`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `4,400` bytes，`107 / 203` 是 `4,416` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 112 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 113 — Qwen3-VL decode mRoPE 主机拷贝不再查询 context`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter113_qwen3_vl_mrope_copy.md) 用 `cuMemcpyHtoDAsync` 把 mRoPE 的主机表抄到设备。CPU 数组仍走 `copyto!`。2026-10-09 一次 repeat 的重测 SHA256 为 `c29c0a498bb5eb7f421effdc7212f3205599d968fedc39e13fce7670602def1d`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `4,336` bytes，`107 / 203` 是 `4,352` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 113 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 114 — Qwen3-VL decode tied logits 复用 reshape`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter114_qwen3_vl_tied_matrix.md) 把 tied logits 的输出和 hidden 收成的两张矩阵留住，再走原来的转置 GEMM。2026-10-09 一次 repeat 的重测 SHA256 为 `791f7e29a744f4402f061e12dc81ab1c6cc01ee386fa227ff7a04c8415387cb3`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `4,176` bytes，`107 / 203` 是 `4,192` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 114 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 115 — Qwen3-VL 稳态循环只进入一次具体包装`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter115_qwen3_vl_ready_loop.md) 让长生成的第一步装好具体包装，后面的步在已经知道类型的循环里计时。ready 步本身是 `0` bytes。2026-10-09 一次 repeat 的重测 SHA256 为 `4caaf5d2593f99549eb761f7285bd1d9e4911bba253ed76e33739a2c6145bd3c`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `4,144` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 115 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 116 — Qwen3-VL 稳态计时不再包一层 @sync`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter116_qwen3_vl_ready_timer.md) 把稳态步的 `CUDA.@timed` 换成窗口外同步的 `gc_num` 计数。ready 步本身是 `0` bytes，原先的 `4,144` bytes 是计时器里的 `@sync`。2026-10-09 一次 repeat 的重测 SHA256 为 `36246c5cc9e2d2e47fc1392db105143c6375c87f46109ac803cb65f41699576a`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `0` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 116 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 117 — Qwen3-VL 主机选 token 不再做全长排序`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter117_qwen3_vl_top_two.md) 用一次线性扫描选出前两名。顺序与 `partialsortperm` 相同，相等时保留更小的下标。2026-10-09 一次 repeat 的重测 SHA256 为 `978dd531c9f64d4f0deda0237ce67d62db75712d312bb6406826da636112a02e`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。256-token 主机选择从 `2,739,400` 降到 `308,232` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 117 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 118 — Qwen3-VL 主机 logits 复用一块缓冲`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter118_qwen3_vl_logit_copy.md) 把连续的 BF16 logits 用同步 `cuMemcpyDtoH` 抄进一块复用的主机缓冲。2026-10-09 一次 repeat 的重测 SHA256 为 `1a5ee12eadee76b467864460e202d2a371532eb5637337e1c06056abc882722c`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。256-token 主机选择从 `308,232` 降到 `0` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 118 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 119 — Qwen3-VL 第一次 decode 不再重拷 blocks`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter119_qwen3_vl_ready_install.md) 让 ready 沿用 pack 里已经放下的 blocks。2026-10-09 一次 repeat 的重测 SHA256 为 `ec735216c159c84be0712a9bbe46c35df4600d4bf40e5a5eb7c35667f0d1bbc2`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `40,368` 降到 `37,664` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 119 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 120 — Qwen3-VL attention scratch 计字节不再装箱`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter120_qwen3_vl_attention_bytes.md) 直接把 13 个字段的 `sizeof` 相加。字节公式没有变。2026-10-09 一次 repeat 的重测 SHA256 为 `16645b1138ca6369ca3a0b386ad53422680ae645765a2cc1addbf27d76abebcf`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `37,664` 降到 `35,904` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 120 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 121 — Qwen3-VL attention scratch 共用两块存储`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter121_qwen3_vl_attention_pack.md) 把 attention scratch 的 13 块数组切自两块 BF16/Float32 存储。CPU 路径仍是 `similar`。2026-10-09 一次 repeat 的重测 SHA256 为 `bab6018c177ba1083c6aa1a7e956180d6156b582e0bdd317fa53d65f1f800708`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `35,904` 降到 `34,304` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `56` 降到 `45`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 121 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 122 — Qwen3-VL QK RoPE scratch 共用两块存储`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter122_qwen3_vl_rope_pack.md) 把 QK RoPE scratch 的 12 块数组切自两块 Float32/BF16 存储。CPU 路径仍是 `similar`。2026-10-09 一次 repeat 的重测 SHA256 为 `1a3c49ac4089ae92e1365725899c42fdea28cc98328b0112816e47348944ad97`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `34,304` 降到 `32,864` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `45` 降到 `35`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 122 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 123 — Qwen3-VL QK norm scratch 共用两块存储`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter123_qwen3_vl_qk_norm_pack.md) 把 QK norm scratch 的 7 块数组切自两块 Float32/BF16 存储。CPU 路径仍是 `similar`。2026-10-09 一次 repeat 的重测 SHA256 为 `802f5ab3a2f4499dfff4f5b7de66b639145ae70a950128ec592976e69edf434f`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `32,864` 降到 `32,224` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `35` 降到 `30`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 123 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 124 — Qwen3-VL hidden norm scratch 共用两块存储`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter124_qwen3_vl_hidden_norm_pack.md) 把 hidden norm scratch 的 6 块数组切自两块 Float32/BF16 存储。CPU 路径仍是 `similar`。2026-10-09 一次 repeat 的重测 SHA256 为 `02074e31b3194d537e593cc6289178fb862cd088544710a6d8958db55a75bccc`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `32,224` 降到 `31,744` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `30` 降到 `26`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 124 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 125 — Qwen3-VL MLP activation scratch 共用两块存储`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter125_qwen3_vl_mlp_pack.md) 把 MLP activation scratch 的 5 块数组切自两块 Float32/BF16 存储。CPU 路径仍是 `similar`。2026-10-09 一次 repeat 的重测 SHA256 为 `7ffc03b19d4421bd06c3a98c583664b2765261adeab657554d01bfdfde9353d2`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `31,744` 降到 `31,424` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `26` 降到 `23`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 125 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 126 — Qwen3-VL hidden residual scratch 共用两块存储`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter126_qwen3_vl_residual_pack.md) 把 hidden residual scratch 的 4 块数组切自两块 Float32/BF16 存储。CPU 路径仍是 `similar`。2026-10-09 一次 repeat 的重测 SHA256 为 `6db4aa2978fc8e80b064352f4968d6ccbeb236c6057f852244907eb84cff5336`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `31,424` 降到 `31,264` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `23` 降到 `21`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 126 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 127 — Qwen3-VL ready 不再拷贝 blocks`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter127_qwen3_vl_ready_pack.md) 让 ready 只留着 pack，不再把 blocks 拷进自己。2026-10-09 一次 repeat 的重测 SHA256 为 `e5f49acc926b4b205186f93ed9f42c8e3c21583ffc5f1b4c01085e6f6594ed73`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `31,264` 降到 `25,856` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 127 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 128 — Qwen3-VL 第一次 decode 不再包一层 @sync`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter128_qwen3_vl_first_timer.md) 把第一次 decode 的 `CUDA.@timed` 换成窗口外同步的 `gc_num` 计数。多出来的 `4,144` bytes 是计时器里的 `@sync`。2026-10-09 一次 repeat 的重测 SHA256 为 `ee02b9b657eaef91346f255c6c2401ff1ba2a4e92f5756d6f8ef4952e7ce4016`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `25,856` 降到 `21,712` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 128 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 129 — Qwen3-VL 参数 pack 随 cache 创建`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter129_qwen3_vl_cache_pack.md) 把 blocks 那份 tuple 的拷贝挪到 static cache 创建时。第一次 decode 直接复用。2026-10-09 一次 repeat 的重测 SHA256 为 `137d69319e472b2faaf15ca5e89b097ebf87d09142d668a64fec64ba12b677c5`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `21,712` 降到 `19,024` bytes。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 129 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 130 — Qwen3-VL 九块 BF16 scratch 共用一块存储`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter130_qwen3_vl_bf16_tails.md) 把 QKV、gate/up、mRoPE、token embedding 和 tied logits 这 9 块 BF16 数组切自同一块存储。CPU 路径仍是 `similar`。2026-10-09 一次 repeat 的重测 SHA256 为 `31ee2e77b9a8bb327e803e73521791ba66eff6e5abb6e0b6770b89ca7b89c469`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `19,024` 降到 `17,872` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `21` 降到 `13`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 130 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 131 — Qwen3-VL decode scratch 共用两块存储`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter131_qwen3_vl_decode_workspace.md) 把第一次 decode 的 13 块父存储收成一块 BF16 和一块 Float32。CPU 路径仍是 `similar`。2026-10-09 一次 repeat 的重测 SHA256 为 `2bc4e279c7355bd436203dd0982ce47b88b07c837d99911eecab08a0f49b8487`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `17,872` 降到 `14,912` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `13` 降到 `2`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 131 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 132 — Qwen3-VL 复用 kernel 参数盒`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter132_qwen3_vl_param_reuse.md) 在 scratch 换成新数组时改写已有参数盒里的设备指针。2026-10-09 一次 repeat 的重测 SHA256 为 `1fb6be933ff633abbcd6c6126cf3924496534843d9871915d929efd07d97138b`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。128/256 的第一次 decode CPU 从 `14,912` 降到 `9,168` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 132 于 2026-10-09 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 133 — Qwen3-VL scratch 切片共用父引用`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter133_qwen3_vl_shared_ref.md) 让 decode scratch 的切片共用父缓冲的 `DataRef`，两块父缓冲留在 cache 上。CPU 路径仍是 `similar`。2026-10-10 一次 repeat 的重测 SHA256 为 `103dc1d18457d27054ddad1215f1d0b777b98694747e9b426f5101e0cc9230dd`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `9,168` 降到 `7,408` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 133 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 134 — Qwen3-VL 复用 reshape 矩阵`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter134_qwen3_vl_reshape_reuse.md) 在新的 scratch 上改写已有 QKV、tied、query 和 attention 投影矩阵的指针和形状。2026-10-10 一次 repeat 的重测 SHA256 为 `92cce38e05d6123d6f55f4a520cbc4c7df36ce3be53339690296fafa904cb17a`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `7,408` 降到 `6,768` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 134 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 135 — Qwen3-VL 复用 scratch 切片`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter135_qwen3_vl_slice_reuse.md) 让后来的请求复用第一次 decode 的 56 张 scratch 切片，只改指针和形状。2026-10-10 一次 repeat 的重测 SHA256 为 `526066a3cdf57673e5384c36a625c1acd2861a451a5dd47a24c1c5f9af48640b`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `6,768` 降到 `3,264` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 135 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 136 — Qwen3-VL 复用请求直接安装 Ready`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter136_qwen3_vl_shell_ready.md) 让后来的请求把复用的 scratch 直接装进具体类型的 Ready，不再装进 `Any` 字段。2026-10-10 一次 repeat 的重测 SHA256 为 `1cad8aca2a56b0149cd8533d45bb3d3230e1b16529216408bf1c8caa408454bf`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `3,264` 降到 `1,312` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 136 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 137 — Qwen3-VL 复用 Ready`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter137_qwen3_vl_ready_reuse.md) 让后来的请求复用同一个 Ready，只换新容量的 attention scratch。2026-10-10 一次 repeat 的重测 SHA256 为 `72409ccf67d9ceb0848d2a1de2fc82e7aa0a2c654ac81a66d336faa3a19e1365`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `1,312` 降到 `800` bytes。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 137 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 138 — Qwen3-VL 复用父缓冲`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter138_qwen3_vl_parent_reuse.md) 让后来的请求在已有父缓冲装得下时不再 `similar` 新的两块。2026-10-10 一次 repeat 的重测 SHA256 为 `1111c98b93bca2cd344bb4cc4468898b8d2a77fb9b5dc4ceebb21e48b80a3ccd`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `800` 降到 `352` bytes。这三次的第一次 decode GPU 字节都降到 `0`，分配次数都从 `2` 降到 `0`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 138 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 139 — Qwen3-VL attention capacity 原地更新`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter139_qwen3_vl_attention_capacity.md) 让后来的请求原地改 attention scratch 的 `capacity`，不再新建这个对象。2026-10-10 一次 repeat 的重测 SHA256 为 `d3597accee924dba321e9252a6f9411fbd6838152971d5a9c28302ba1a3fca42`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `352` 降到 `192` bytes。第一次 decode 的 GPU 字节仍是 `0`，分配次数仍是 `0`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 139 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 140 — Qwen3-VL 复用入口不再装箱 spec`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter140_qwen3_vl_reuse_entry.md) 把复用路径拆出大函数，并在具体函数里从 pack 读取 text spec。2026-10-10 一次 repeat 的重测 SHA256 为 `65ce9f34941b20837d9aeae43badbf13e7bc03366a1ba0c1a26ce8303bda0bf4`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `192` 降到 `48` bytes。第一次 decode 的 GPU 字节仍是 `0`，分配次数仍是 `0`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 140 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 141 — Qwen3-VL 静态 Ready 调用`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter141_qwen3_vl_static_ready.md) 用 BF16 Ready 的具体类型把 steady 调用收成静态调用。2026-10-10 一次 repeat 的重测 SHA256 为 `f9a66705ccb388606f478839ac20770733c0c008905ccdcd53f35ee599362831`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `48` 降到 `32` bytes。第一次 decode 的 GPU 字节仍是 `0`，分配次数仍是 `0`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 141 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 142 — Qwen3-VL 第一次 decode 直接调用 Ready`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter142_qwen3_vl_ready_call.md) 让第一次 decode 的计时窗口和稳态步一样，直接调用具体 Ready。2026-10-10 一次 repeat 的重测 SHA256 为 `c838c5f037c16a35820eb45aa8fbe7d93139a519ab7fac1f3946e6947053ccc6`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 都从 `32` 降到 `0` bytes。第一次 decode 的 GPU 字节仍是 `0`，分配次数仍是 `0`。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 142 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 143 — Qwen3-VL GPU 的 BF16 转 Float32 直接拷贝`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter143_qwen3_vl_f32_copy.md) 让 GPU 上的 `_bf16a_f32` 用 `copyto!` 写出和 `1.0f0 .* x` 相同的值。CPU 路径仍是原来的广播。2026-10-10 一次 repeat 的重测 SHA256 为 `f132e3624ccb19b175babe19eafd447c3300356e738edeada965fc11a6a4f0ad`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 仍是 `0` bytes。256 的 prefill CPU 从 `8,007,336` 降到 `6,918,616` bytes，prefill GPU 仍是 `858,377,949` bytes、`4240` 次。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 143 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 144 — Qwen3-VL GPU 的 BF16 转 Float32 复用 kernel`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter144_qwen3_vl_promote_kernel.md) 让连续的 GPU 数组复用同一个转换 kernel，按 `1.0f0 * Float32(x[i])` 写入。不连续的数组仍走 `copyto!`。CPU 路径仍是原来的广播。2026-10-10 一次 repeat 的重测 SHA256 为 `25f498529f6e84e7a8e2902b5e02c79e5fb62519a1472e5e015d8b0fcb9ab0a7`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0` bytes。32/128/256 的第一次 decode CPU 仍是 `0` bytes。256 的 prefill CPU 从 `6,918,616` 降到 `5,657,880` bytes，prefill GPU 仍是 `858,377,949` bytes、`4240` 次。32-token prefix 仍与 HF exact，128/256 仍在 step 70 分叉，margin `0.02797699`。Chapter 144 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32，也不声称整条 decode 零分配。

[`Chapter 145 — Qwen3-VL 静态 decode 的完整参数绑定`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter145_qwen3_vl_parameter_binding.md) 修复共享 embedding 时替换 blocks、final_norm 或 spec 仍沿用旧 pack/Ready 的问题。参数绑定变化会重建派生工作区，相同参数继续保留 Ready/scratch。CPU BF16 的 300 项新增回归与 RTX 4090 D 的 456 项 CUDA 参数绑定回归通过，覆盖 reset/re-prefill、两步 logits 与各层有效 K/V 对照、无效输入不修改状态。真实 2B 的 32/128/256-token 剖面保持稳态 CPU/GPU 零分配；首次 decode 为 10,816 CPU bytes。32-token 与 oracle exact，长生成仍在原来的 step 70 分叉。随后 Chapter 146 继续修复跨 cache 工作区共享。

[`Chapter 146 — Qwen3-VL CUDA 工作区的请求所有权`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter146_qwen3_vl_workspace_ownership.md) 修复不同 cache 共享可变 Ready/scratch 的问题。26 项 GPU 生命周期回归和 456 项 CUDA 参数绑定回归通过；真实 2B 的 32/128/256-token 轨迹及逐步 logits 哈希与修复前一致。新 cache 的首次 decode 分配两块独立父缓冲，分别为 `1,043,332 / 1,461,124 / 2,018,180` GPU bytes，后续每步仍为 CPU/GPU 零分配。同一 cache 的 reset 继续复用原存储。

[`Chapter 147 — Qwen3-VL 显式复用高层生成 cache`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter147_qwen3_vl_generation_reuse.md) 支持在 token 与原始图文接口中传入 `cache=existing_cache`。完整输入准备通过后才 reset，失败保留旧请求。421 项 CPU 回归通过；真实 RTX 4090 D 上 image → image → text → image 的 token、逐步 logits 和有效 K/V 与 fresh 对照一致，Ready、工作区和 K/V 存储身份保留，独立 cache 地址不重叠。

[`Chapter 148 — Qwen3-VL 可重放采样生成`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter148_qwen3_vl_sampling.md) 已 Closed：token/raw 图文接口支持 temperature、top-k、top-p、固定 uniform 与采样分布 trace；CPU 专项 `1345/1345` 与 RTX PRO 5000 72GB BF16 的 32/128/256-token fresh/reused 对照通过，逐步 logits、分布和有效 K/V exact，独立采样 oracle 与 top-k=1/greedy 对照通过。DSW 默认集成 `16,825` 项通过；[GPU 报告](benchmark_results/qwen3_vl_sampling/summary.json)。默认 greedy 保持原行为。

[`Chapter 149 — Qwen3-VL 多图生成与上下文预算`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter149_qwen3_vl_multi_image.md) 已 Closed：支持同/跨 user 消息的多图、greedy/sample 与显式 static cache 复用，修复视觉 token 重复预算、极小 temperature 溢出及 BF16 context GEMM 的容量步长差异。独立 Transformers 双图 oracle 两次导出逐字节一致；沙箱外 RTX 4090 D 上 Float32/BF16 共 24 个 8-token 请求的 raw/token、dynamic/static/reuse 全部通过，Float32 HF 最大 logits 误差 `5.82e-5`。修复后多模态 CPU 回归 `5,665` 项、专项 GPU `98` 项通过；[GPU 报告](benchmark_results/qwen3_vl_multi_image/summary.json)。

[`Chapter 42 — 显式环境事件记忆写回与因果验收`](notes/episodes/episode08_environment_action_loop/chapter42_environment_event_memory.md) 在 ModelScope Qwen3-8B / RTX 4090 D 上让 8 个 full-feedback writer 以 BFS 最短路 `8/8` clean success，显式写出 8 条事件；fresh-load 后 CPU Qwen3-Embedding raw top-1 / exact-spec 都是 `8/8`。三个无中间反馈 reader 臂为 no-memory `0/8`、retrieved `7/8`、等 token 且机械 non-solving 的 mirrored distractor `0/8`，相关记忆相对两组对照的双侧精确 McNemar p 均为 `0.015625`。`grid/08` 是正确检索后的执行失败，不是 retrieval miss；32 条轨迹已在不加载两套模型且不追加 journal 的第二进程完整 replay。环境事件记忆条目已关闭；Episode 08 仍保留跨 adapter timeout / execution failure / e-stop / idempotent action safety 缺口。

[`Chapter 41 — Qwen3 MoE grouped scattered expert-cache dispatch`](notes/episodes/episode06_qwen3_moe_and_model_expansion/chapter41_qwen3_moe_grouped_scattered.md) 在官方 30B 同进程 2-token 与 32-token 三路对照中，让 grouped WMMA 直接读取 generation-safe expert pointer tables；两条 grouped 路径的 prefill/decode logits、逐层 routes 与每次 I/O/cache traffic 全部 exact，并消除 `10.560 / 16.930 GB` logical active concat。它选择的下一架构 Qwen3-VL 已由 Chapter 43 启动并关闭 vision-only 第一阶段。

[`Chapter 40 — 确定性 GridWorld observation/action 与真实反馈闭环`](notes/episodes/episode08_environment_action_loop/chapter40_deterministic_gridworld.md) 首次用环境终态而非模型自述判定任务成功：冻结 8 题的 BFS oracle 与 Qwen3-4B full-feedback 都是 `8/8`、44 个动作、0 个非法动作，模型逐题走出最短路；首轮 prompt 完全相同的 feedback-withheld 臂为 `0/8`、67 个非法/失败动作，配对 McNemar p=`0.0078125`。第二进程重算 148 / 148 prompts、140 / 140 tool outcomes、132 / 132 transitions 与 16 / 16 final states。

[`Chapter 39 — 跨请求、可回放的语义记忆闭环`](notes/episodes/episode07_agent_closed_loop/chapter39_persistent_semantic_memory.md) 已把版本化 append-only journal、fresh-load 严格恢复、exact semantic index 和 retrieval context 接入真实 Qwen3：冻结 12 个 private-fact tasks 上 retrieval top-1 / recall@1 均为 `12/12`，no-memory / retrieved / 等 token 干扰三臂为 `0/12 / 12/12 / 0/12`，两组精确 McNemar p 均为 `0.00048828125`；第二进程 36 / 36 条完整 prompt/context 轨迹 replay 一致。默认专项为 `100 / 100`，加真实 Qwen3-4B tokenizer 为 `112 / 112`。

[`Chapter 38 — 工具到底帮不帮得上忙`](notes/episodes/episode07_agent_closed_loop/chapter38_qwen3_tool_task_success.md) 在同一批 150 道 GSM8K 上做了一次配对对照：无工具基线 `141/150 = .940`，声明计算器后 `137/150 = .913`，再加一句要求使用工具的 system message 仍是 `137/150`。**掉的题几乎全部没有调用工具**（`tool-declared` 掉 6 题、调用过工具的 0 题），所以测到的是「在 prompt 里声明工具」这件事本身对 greedy 解码的扰动，而不是工具的效用；两次下降的精确 McNemar p 为 `0.29` / `0.39`，150 题分辨不了 `2.67` 个点。

[`Chapter 37 — Qwen3 dense 任务质量基线`](notes/episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality.md) 第一次回答「复现出来的模型答对率是多少」：冻结 MMLU 200 题 + GSM8K 150 题，0.6B/1.7B/4B 的 MMLU loglikelihood 为 `.365 / .395 / .555`，4B 的 GSM8K 为 `141/150 = .940`。同时给出一条本章最重要的负结果——**MMLU loglikelihood 的逐题决策在 BF16 下不可复现**，既不跨 dtype，也不跨设备，甚至不跨同一实现里两条数学等价的写法：协议对齐后与 HuggingFace fp32 参照的一致率为 `193/200 = 96.5%`；同一份权重同一协议，CUDA 给 `73`、CPU 给 `74`、fp32 给 `70`；我们自己 fast 与 general 两条路径之间也有 `6/200` 翻转。accuracy 的极差 2 个点仍远小于 Wilson 区间宽度，标题数字可用，但逐题一致的主张不成立。

[`Chapter 36 — Qwen3 tools chat template HF parity 与 4B 工具调用闭环`](notes/episodes/episode07_agent_closed_loop/chapter36_qwen3_tools_chat_template.md) 用官方 Jinja 模板经 CPython 渲染的外部 reference，把 chat template 的全部分支做到逐字节 parity（30 / 30 case，真实 4B tokenizer 下 token id 亦逐位相同），并修复了 Chapter 08 遗留的两条真实分歧：历史 assistant 的 `<think>` 块未剥离、以及无 user 消息时 `last_query_index` 方向相反。开启 `--thinking` 的多轮聊天从第 2 轮起会命中前者。

[`Chapter 35 — Qwen3 MoE bounded host projection-buffer reuse`](notes/episodes/episode06_qwen3_moe_and_model_expansion/chapter35_qwen3_moe_host_buffer_reuse.md) 在明确 CUDA pageable、pinned 与 CPU identity 的不同 ownership 后，以 72 MiB final-matrix pool 配合 Chapter 34 的 24 MiB raw pool。30B-A3B English32 同进程 A/B 的 cold/revisit Julia allocation 从约 `28.967 GB` 降到 `0.288 GB`（`99.01%`），时延分别加速 `1.315× / 1.296×`，所有输出 exact；CPU 与 pinned async 自动保持无 final pool。

目前已经具备：

- 手写与批量 scaled dot-product attention、因果遮罩和 Multi-Head Attention。
- 支持 legacy interleaved 与 HF rotate_half 配对的 RoPE、learned absolute position、pre-norm TransformerBlock 和 decoder-only GPTModel。
- 可独立切换的 LayerNorm / RMSNorm、GELU / GELU-New / SwiGLU、projection bias / LM-head bias、untied / tied embedding-output projection；legacy 默认保持不变。
- 字符级 Tokenizer、DatasetLoader、next-token loss 和训练循环。
- 无泄漏 train / validation 划分、采用补偿求和的 token-weighted evaluation / perplexity，
  训练/评估指标无法有限表示为 Float32 时显式报错，以及带有限 Float32
  超参数边界的 global gradient norm clipping。
- checkpoint v2、设备无关保存/加载、确定性断点续训和 v1 legacy checkpoint 迁移。
- 基于 Zygote 的常规训练，以及 Reactant/Enzyme 驱动的 XLA 训练路径。
- greedy、temperature、top-k、top-p 文本生成；Qwen3 可严格读取官方 generation config，并支持固定 uniform 流的可重放采样。
- 动态 KV Cache 的 prefill / decode，以及面向 XLA 的固定形状 KV Cache 和编译后增量解码。
- Qwen3 BF16 常驻 session：固定容量 KV、bounded chunked prefill、
  last-token-only vocabulary projection、EOS/采样、chat history token
  预算与最老 turn-pair 裁剪；4K/4090 D profile 已完成真实权重验收。
- Qwen3-8B BF16 XLA single-residency session：safetensors 逐层直接组装
  packed compact tree，只做一次递归 device transfer；固定形状 64-token
  prefill 与单 token decode 共用 4K 静态 KV。4090 D 日常 CLI 当前明确为
  batch-1 greedy，sampling 仍走 CUDA eager 路径。
- Qwen3-8B XLA loopback resident service：严格的 `/healthz` 与
  Ollama-compatible `/api/generate` 子集支持 buffered/NDJSON、UTF-8
  安全 streaming、context/options fail-closed 和 single-flight；轻量
  client 只读取 tokenizer，权重与 compiled executable 常驻 server。
- full / dynamic / static KV Cache correctness matrix，以及 CPU、CUDA GPU、XLA CPU、XLA GPU 四后端 benchmark。
- 原始 Qwen3 MoE 的 Float32 top-k router、逐 expert SwiGLU、full/dynamic/static cache，以及 Float32/native BF16 的路由后 active-expert 流式读取。官方 30B-A3B 的 48 层 prompt/cache-decode parity 已冻结：Float32 top-8 集合 `1,152 / 1,152` 一致、BF16 路由槽位重合 `95.92%`，两种模式最终 argmax 均一致。`HFQwen3MoEOffloadSession` 让 attention/router/norm/LM head 与 40K KV 常驻 GPU，expert 在路由后按层读取并用局部 id 交给 scalar 或 grouped WMMA；最坏工作集硬下限 `7.166 GiB`。device cache 可选 global/layer-balanced LRU，按实际 expert-layer bytes 预算，支持跨请求保留、显式清空和运行时重配；scalar 与 grouped CUDA 都可用 scattered pointer-table dispatch 消除 active tensor 拼接，有界复用 pointer/workspace state，并配置 forced-GC cadence。cache miss 可显式选择 bounded parallel host reads 与 CUDA pinned upload；32-token trace 的 reader 默认上限为 8。严格相邻 batch read 已实现，但真实 workload 证明 coalescing 更慢，默认仍逐 tensor 读取；同 dtype多维 decode、raw payload 与 pageable final host-matrix allocation 已依次消除。
- Qwen3-VL-2B-Instruct 的双 registry immutable revision、13-file checksum、
  strict text/vision config 与完整 625-tensor BF16 shape/payload contract；raw
  PNG/JPEG/RGB decode、官方 CPU UInt8 bicubic、normalize、grid/token count 与
  merge-order patchify；content-list chat、VL tokenizer profile、placeholder
  expansion 和 T/H/W mRoPE；3D patch embedding、position interpolation、vision
  RoPE、24-layer per-temporal-frame packed attention、三个 DeepStack mergers、
  main merger，以及 main visual replacement/DeepStack injection 后的 28-layer
  decoder prefill；请求级 dynamic KV baseline、bounded preallocated static KV、
  cached prefill、单 token decode、reset/reuse 和 raw single-image greedy generation
  已接通。Float32 RTX 4090 D 已完成
  Transformers 4.57.0 的 prefill/decode/token/text strict gate；BF16 static/dynamic
  decode 只完成 same-device bitwise smoke，并单独记录相对 Float32 oracle 的跨 dtype
  边界，不声称 HF BF16 strict parity。
- 六个官方 Qwen3 dense 规格的 immutable revision/config checksum、自动识别、显式 variant 校验、精确参数量；严格的 BF16/F32 safetensors 单文件/分片读取、HF 参数映射与显式 0-based token-id 边界转换。
- Qwen3-Embedding-0.6B 的独立 immutable revision/8-asset checksum、
  151,669-vocabulary/32K contract、embedding tokenizer 尾 token 与
  base-model safetensors namespace；BF16 hidden-state 前向不分配
  vocabulary logits 或保留 KV cache。
- instruction-aware query、变长批 attention mask、last-token pooling、
  L2 normalization 与 1024/512/256/128/64 维 MRL；内存内 dense exact
  cosine semantic memory 可关联 metadata，并有真实 notes 检索示例。
- 版本化 append-only agent memory journal：保存 source text 与 string metadata，
  fresh load 严格校验 schema/sequence/ID/checksum，启动时重建 exact embedding
  index；retrieval query、命中 ID/score、注入内容与 prompt 均带 sha256，可离线 replay。
  冻结私有事实三臂实测为 `0/12 / 12/12 / 0/12`，相关记忆同时胜过无记忆与等 token 干扰；
  clean successful GridWorld episode 还可经显式 policy 写为 canonical event，同 run ID 幂等，
  authoritative spec/source binding 和生产 exact-spec context 均 fail closed。
- Qwen3 weight-only INT8 per-channel / packed groupwise INT4，以及统一的
  `QuantizationPlan`：可按 one-based layer、projection 与独立 LM head
  选择 INT4/INT8/BF16，streamed/in-memory 路径共用策略；真实树统计与
  topology 估算逐 byte 对齐。`ActivationCalibration` 可用独立 token
  逐层采集每个线性输入的 second moment，并以 `:activation_mse` 做
  diagonal activation-aware clipping；这不是完整 AWQ/GPTQ。
- Qwen3-0.6B 逐层 hidden states、full logits、dynamic/static cache decode 的真实 HF reference parity；真实权重测试显式 opt-in，默认测试保持离线。
- Qwen3-0.6B 的 16-step 官方 sampled reference parity、position 40,959 独立 Transformers RoPE fixture，以及 CPU/CUDA/Reactant-XLA GPU 真实推理 benchmark。
- 严格的 Qwen3 HF tokenizer：NFC、目标 regex、ByteLevel、imported BPE、added/special tokens、artifact/checkpoint 与 provenance fingerprint。
- 官方 Qwen3 chat template 的全部分支：`# Tools` 头、assistant `tool_calls`、`tool`
  角色的 `<tool_response>` 合并、think 块拆分与 `last_query_index` 反向扫描，30 / 30
  case 与 CPython + Jinja2 渲染的外部 reference 逐字节相同；`tojson` 按 CPython
  `json.dumps(ensure_ascii=False)` 语义复刻，含 CPython `repr(float)` 与任意精度整数，
  无序 `Dict` 与会窄化数字的 `JSON3.Object` fail closed。tools / tool 角色 /
  `tool_calls` 以官方模板 sha256 为准入条件。
- 不使用 `eval` 的算术求值器与 calculator 工具，以及同批题 A/B 的配对统计（2×2 不一致对 +
  精确 McNemar）；准确率相同的两个臂仍可能有 8/150 题在两个方向上互换，只有配对表能看见。
- 任务质量评测基线：冻结的 MMLU/GSM8K 子集（含许可、上游 row_idx 与 sha256 provenance）、
  loglikelihood 与 generative 两种协议、机械且写死的答案抽取规则，以及强制同时报出
  Wilson 区间、未解析数、截断数与格式合规数的报告口径。
- 最小工具闭环：工具声明与注册、`<tool_call>` 解析与合法性判定、沙箱化内置工具，以及
  「观察 → 决策 → 调用 → 回填 → 再决策」的多 step 循环；每一步记录 prompt sha256 与
  generated ids，可在不加载模型的情况下离线 replay。
- 确定性环境闭环：通用 observation/action/transition 类型、hidden-wall GridWorld、唯一 allowlisted
  `move(direction)` 副作用面、动作预算和环境终态评分；Qwen3-4B full-feedback 8 / 8 最短路完成，
  feedback-withheld 0 / 8，模型 prompt、工具结果和环境状态可联合 replay。Qwen3-8B 的 8 条 clean
  writer 事件在 fresh-load 后 raw/exact-spec `8/8` 命中；无反馈 reader 的 no/retrieved/等 token 干扰
  为 `0/8 / 7/8 / 0/8`，32 条 writer/reader 轨迹可 tokenizer-only replay。
- full/dynamic/static/XLA 的真实 greedy text-generation parity。
- 严格的 GPT-2 config、Float32 safetensors、Conv1D/fused-QKV 映射与 GPT-2 byte-level BPE adapter；冻结 revision/checksum 不匹配时 fail closed。
- GPT-2 124M 的 10 组 tokenizer corpus、embedding、12 层 residual、final hidden、full logits 与 full/dynamic/static 8-step greedy text 均通过 Transformers reference parity。
- GPT-2 124M 的 16/64/256-token CPU/CUDA correctness 与 steady-state benchmark，以及 learned-position/GELU-New XLA 同构 smoke。
- 围绕 Attention、RoPE、prefill/decode 和 KV Cache 的 Pluto 可视化学习笔记。
- 默认测试套件全部通过；Reactant/XLA 专项测试需显式启用。

尚未具备：

- GPT-2 的 WebText 从零训练、论文 zero-shot quality、Medium/Large/XL、cross-attention 与分类 head 未复现；当前完成的是 124M 官方 checkpoint 的 Float32 推理/架构复现。
- Qwen3 MoE 官方 30B-A3B checkpoint 的 40K cache 容量、短/32-token GPU offload、跨请求 device LRU、中英文自然文本 cache-budget sweep、scalar/grouped CUDA scattered cache 与 500-request reuse 生命周期已实跑，但 full-window 40K prefill、长序列生成质量、layer-ahead 异步预取、grouped workspace byte cap、完整 AWQ/GPTQ、
  activation/KV-cache 量化与量化 GEMM；30B 的 48 层 prompt/cache-decode 真实 parity 与 dense 0.6B—32B 真实权重
  parity、native BF16、weight-only INT8/INT4 与 diagonal
  activation-aware clipping 已完成，不能再沿用早期“只验证 0.6B”的边界。
- 通用 Jinja 渲染器：Chapter 36 的实现是按官方模板逐分支手写的 Julia 渲染，并以模板 sha256 作为准入条件，不是通用模板引擎。
- 更完整的质量评估：Chapter 37 只覆盖 0.6B/1.7B/4B 与 8 个 MMLU subject，且全部是 0-shot、
  greedy 单次；8B 及以上、5-shot、多 seed 方差与更大 token 预算下的 generative 上界都未做。
  本章数字是本仓库自己的基线，不能与官方榜单并列。
- ANN/reranker、通用 redaction/摘要/遗忘、并发 writer、规划与反思；Chapter 42 仍是 single-writer
  append-only journal，同 run ID 幂等但不同 run 可重复写同一事实，只接纳 clean successful GridWorld
  episode，不是完整长期记忆系统。
- Qwen3-VL 已支持图像、本地视频和混合会话。单条支持动态及预分配缓存、贪心与采样。
  已在 96×128 视频上实测 128 帧，双图生成实测 128 个 token。批量入口支持左侧补齐、
  动态与静态缓存、按会话设置解码策略及逐词元回调。运行中增补或替换会话、整图编译、音频理解和
  更长视频的显存上限仍待验证。BF16 与 Float32 的长序列贪心输出仍可能分叉。
- 连续控制、动力学、外部 simulator 与实体机器人 adapter；Chapter 40/42 只有离散确定性 GridWorld，
  生产记忆强制 exact-spec，cross-spec 只用于 diagnostic control。timeout、execution failure、e-stop 与
  idempotent action safety 尚未定义，不等于具备真实设备控制或物理安全。
- 在线或持续学习机制。

更详细的能力盘点、验证范围与建议里程碑见 [`notes/current_status.md`](notes/current_status.md)。

大模型权重与真实 reference 存放在仓库外的持久模型目录，不使用易清理的
`/tmp`，也不提交进 Git；历史资产机器使用 `/home/yj/models/`，当前验证机
使用 `/home/ubuntu/models/modelscope/`。Qwen3 六尺寸（0.6B—32B）、
Qwen3-Embedding-0.6B、Qwen3-VL-2B-Instruct 与 GPT-2 124M 的完整资产和恢复命令见
[`notes/local_model_assets.md`](notes/local_model_assets.md)，六个 Qwen3
dense config 规格见 [`Chapter 11`](notes/episodes/episode03_model_family_and_large_weights/chapter11_qwen3_dense_family.md)，
Qwen3-VL vision-only 边界见 [`Chapter 43`](notes/episodes/episode09_qwen3_vl_multimodal_perception/chapter43_qwen3_vl_vision_architecture.md)，raw processor/chat 与 decoder prefill 边界见 [`Chapter 44`](notes/episodes/episode09_qwen3_vl_multimodal_perception/chapter44_qwen3_vl_multimodal_prefill.md)，dynamic cache/decode 与完整单图 greedy 边界见 [`Chapter 45`](notes/episodes/episode09_qwen3_vl_multimodal_perception/chapter45_qwen3_vl_dynamic_decode.md)，bounded static K/V 与 request-state reuse 边界见 [`Chapter 46`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter46_qwen3_vl_static_cache.md)，长生成 allocation profile 协议与当前 Open 边界见 [`Chapter 47`](notes/episodes/episode10_qwen3_vl_efficient_generation/chapter47_qwen3_vl_long_generation_profile.md)。

## 演进路线

```text
模型基本组件
    ↓
可训练、可生成、可评估的模型闭环
    ↓
记忆 + 规划 + 工具 + 多模态的智能体核心
    ↓
感知 → 决策 → 行动 → 反馈的具身闭环
    ↓
能长期互动、持续适应的“有生命感”AGI
```

模型组件不会在进入下一阶段后停止建设；它会始终作为底层主线，与智能体和具身实验互相驱动。

## 记录节奏

- **Chapter**：目标驱动的逻辑研发章节，不与自然周绑定。每章先定义核心问题、交付物和 Close 条件；条件满足后立即复盘关闭。
- **Episode**：围绕一条完整能力主线组织多个 Chapter，不与自然月绑定；主题闭环后总结验证证据、关键学习、失败尝试、架构决策和下一卷重点。
- **状态快照**：每次 Chapter Close 后按需更新，只描述仓库此刻真实具备的能力，明确区分“已实现”“已验证”和“尚未开始”。

```text
Open Chapter → 执行与验证 → 满足 Close 条件 → 复盘并更新状态 → Open Next Chapter
```

记录索引与模板见 [`notes/README.md`](notes/README.md)。

## 仓库结构

```text
src/
├── LifeAI.jl      # 按依赖顺序组装实现
├── api.jl         # 按职责分组的公共 API 清单
├── core/          # Attention、RoPE、Transformer、sampling
├── data/          # Tokenizer 与 DatasetLoader
├── io/            # HuggingFace config / safetensors 权重加载
├── models/        # GPT 模型
├── train/         # Zygote / Reactant-XLA 训练
├── generation/    # 共享采样/输入边界、文本生成与 KV Cache
├── agent/         # 工具、持久记忆、环境/action loop
└── eval/          # 任务质量、记忆与环境闭环评测

test/
├── runtests.jl    # 按 Episode / Chapter 分组的统一入口
├── episodes/      # 与 notes/episodes 一一对应的测试与 fixture
└── support/       # 跨 Chapter 复用的测试构造器与资产定位工具
examples/          # 最小训练和生成示例
notebook/          # 可交互的原理与实验记录
notes/
├── README.md      # Episode / Chapter 总目录
├── episodes/      # 按主题卷组织的 Chapter 正文
└── templates/     # Episode / Chapter 模板
```

## 开始使用

安装依赖：

```bash
julia --project=. -e 'using Pkg; Pkg.instantiate()'
```

运行默认测试：

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

在具备对应 XLA 后端的环境中运行专项测试：

```bash
LIFEAI_TEST_XLA=true julia --project=. -e 'using Pkg; Pkg.test()'
```

运行[预训练模型示例](examples/sd15.jl)前，按[第 187 章](notes/episodes/episode17_pretrained_sd/chapter187_inference.md)安装可选 Python 环境并设置 `LIFEAI_SD15_PYTHON`。模型约 2.74 GB。使用自己的图文清单和 LoRA 见[第 189 章](notes/episodes/episode17_pretrained_sd/chapter189_pipeline.md)。

```bash
julia --project=. examples/sd15.jl download artifacts/sd15/base
julia --project=. examples/sd15.jl generate artifacts/sd15/base artifacts/sd15/cup.png \
  "a red ceramic coffee cup on a wooden table"
julia --project=. examples/sd15.jl demo artifacts/sd15/base artifacts/sd15/run
```

运行[真实照片训练示例](examples/stable_diffusion.jl)，首次运行会下载并校验四张公开照片。执行 `demo` 后，生成命令可以独立使用训练好的权重。使用自己的图文清单见[第 185 章](notes/episodes/episode16_stable_diffusion/chapter185_training.md)。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. examples/stable_diffusion.jl demo
julia --project=. examples/stable_diffusion.jl generate artifacts/stable_diffusion/model.jls \
  artifacts/stable_diffusion/pair.png "绿眼睛的虎斑猫特写" "木桌上的红色咖啡杯"
```

在 CPU 上运行[中文提示词文生图示例](examples/text_to_image.jl)，按顺序生成四张 8×8 彩色条纹图并放大保存到 `artifacts/text_to_image/samples.png`。用 [`--save` 和 `--load`](notes/episodes/episode15_text_to_image/README.md) 可以跨进程复用推理权重。训练数据由脚本生成，示例仅学习这四种提示词。[第 181 章](notes/episodes/episode15_text_to_image/chapter181_text_to_image.md)演示如何复用权重并控制初始噪声。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. examples/text_to_image.jl 红横纹 蓝横纹 红竖纹 蓝竖纹
```

运行[扩散训练示例](examples/diffusion.jl)，无需外部数据或预训练权重。脚本打印固定留出集的训练前后误差和两组采样结果的形状。[第 177 章](notes/episodes/episode14_diffusion_models/chapter177_diffusion_pipeline.md)说明如何取得生成的灰度图数组。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. examples/diffusion.jl
```

运行[自编码器训练示例](examples/autoencoders.jl)，使用合成图像比较 AE、VAE 和 VQ-VAE 的重建结果。使用细节见[连续潜变量](notes/episodes/episode13_latent_models/chapter172_autoencoders.md)和[离散潜变量](notes/episodes/episode13_latent_models/chapter173_vector_quantization.md)。

```bash
julia --project=. examples/autoencoders.jl
```

运行 [Vision Transformer 图像分类示例](examples/vision_transformer.jl)。输入按高、宽、通道、批次排列。设置 `num_classes=nothing` 可以直接提取整图表示，`vit_features` 可同时取得每块图像的特征。

```bash
julia --project=. examples/vision_transformer.jl
```

运行字符级 GPT 训练与生成示例（默认使用 Reactant/XLA GPU）：

```bash
julia --project=. examples/minigpt.jl
```

运行 RMSNorm + SwiGLU + tied embedding 的可恢复训练示例：

```bash
julia --project=. examples/modern_gpt.jl
```

也可以直接构建可独立开关的 modern 配置：

```julia
model = GPTModel(
    vocab_size,
    d_model,
    num_heads,
    num_layers;
    norm_type=:rmsnorm,
    mlp_type=:swiglu,
    tie_embeddings=true,
)
```

RTX 4090 D 上启动 Chapter 20 的 Qwen3-8B BF16 XLA 日常聊天：

```bash
julia --project=. --startup-file=no \
  scripts/run_qwen3_xla_chat.jl \
  /home/ubuntu/models/modelscope/Qwen/Qwen3-8B
```

默认 profile 是 4,096-token 总 context（最多 3,584-token
prompt/history + 512-token output）、batch 1、non-thinking、greedy；
XLA allocator 默认 fraction 为 `0.87` 且不预分配。首次进程仍需约
1.5 分钟编译 prefill/decode executable；Reactant 0.2.275 当前只持久化
autotune cache，不持久化完整 kernel executable。

需要跨请求复用模型时，可启动常驻 HTTP 服务：

```bash
scripts/launch_qwen3_xla_server.sh /path/to/Qwen3-8B
```

RTX PRO 5000 72GB 的原生 40,960-token profile 与独立输出上限可这样配置：

```bash
XLA_REACTANT_GPU_MEM_FRACTION=0.95 \
  scripts/launch_qwen3_xla_server.sh /path/to/Qwen3-8B --cpu-bf16-compat \
  --profile configs/deployment/qwen3_8b_pro5000_72gb_bf16_xla_40k.json \
  --max-new-tokens 40896
```

该 profile 的默认输出仍为 `512`；`--max-new-tokens 40896` 设置服务允许的输出
上限。请求通过 `options.num_predict` 显式选择更大的预算，省略时仍使用 `512`。
输入会向上补齐到 `64` token 的 prefill bucket；每次请求必须满足
`prompt_bucket_tokens + num_predict <= 40960`，因此最大输出预算只适用于输入
落在一个 bucket 的短请求。上下文与输出预算共用容量，不能同时各取最大值。
`0.95` 是按显存余量选择的 XLA allocator fraction，不是额外上下文或输出容量；
可按同卡其他进程的占用调整。

该配置现已在 DSW 的 RTX PRO 5000 72GB 上启动，原 loopback `11435` 服务 ready，
`load_count=1`，HTTP `6/6` 请求成功。实跑 `40896` prompt + `64` output 的
prefill/decode 为 `55.9126 / 7.7723` 秒；`64` prompt + `2048` output 的 decode
为 `99.2522` 秒（`20.6242` tok/s）。最大 `40896` 输出预算已通过请求准入，
`40897` 被拒绝；这不等于实际生成了 40K 输出。中文 NDJSON streaming 与两个
CLI 客户端均已实跑。服务进程实测显存 `34,833,694,720` bytes（约 `32.44 GiB`）；
全机采样峰值 `41,372,614,656` bytes 包含并行 VL 验证进程，不能作为服务独占峰值。
[完整部署验证报告](benchmark_results/qwen3_8b_pro5000_40k/summary.json) SHA256 为
`d2d32c47deb1301f073d0a7fcec2566d7e570c7a3a20fcee27da8b60256efbbb`。

Qwen3 的 CPU RoPE 表、safetensors 读入和量化存储现在使用[经过逐位验证的 BF16 转换](notes/cpu_bf16.md)。Julia 1.12.6 / LLVM 18 在部分 x86-64 CPU 上编译其他 BF16 广播时仍可能报告 `Cannot select ... v16bf16 ... insert_subvector`。启动器保留默认 CPU 特性。遇到这一错误时可使用下列开关。

```bash
scripts/launch_qwen3_xla_server.sh /path/to/Qwen3-8B --cpu-bf16-compat
```

该开关在 Julia 启动前设置 `--cpu-target=native,-avx512bf16`，只调整
CPU 指令生成；模型权重、GPU 计算和 XLA 缓存仍使用 BF16。
`LIFEAI_JULIA_BIN=/path/to/julia` 可选择 Julia 可执行文件。也可直接把
上述 CPU target 参数加到既有 `julia` 启动命令中。

服务会即时输出 host load、参数传输、runtime allocation、prefill compile、
decode compile 的开始及完成耗时。`--quiet-startup` 可关闭这些详细阶段日志，
保留原有启动摘要。库函数默认不输出阶段日志；调用
`load_hf_qwen3_bf16_xla_session` 或 `load_qwen3_xla_http_service` 时，可传入
`on_progress=event -> ...`，接收 `(; stage, status, seconds)`。开始事件的
`seconds` 为 `nothing`，完成事件为阶段耗时；回调抛错会终止加载。

在需要固定 Julia CUDA.jl toolkit 的环境，可将
`configs/deployment/LocalPreferences.cuda12_9.example.toml` 中的配置合并到
仓库根目录的 `LocalPreferences.toml`，再启动新的 Julia 进程。
示例选择 12.9，但不会改变其他用户的默认配置；实际版本应与驱动和可用
artifacts 匹配。该偏好不设置 Reactant_jll 自带 XLA 的 CUDA toolkit。
`LocalPreferences.toml` 是忽略的机器本地文件，请保留已有的其他偏好。

需要 temperature/top-k/top-p sampling 时保留 Chapter 19 CUDA eager 入口：

```bash
julia --project=. --startup-file=no \
  scripts/run_qwen3_cuda_chat.jl \
  /home/ubuntu/models/modelscope/Qwen/Qwen3-8B
```

14B mixed RTN 仍是当前已实证的尺寸上限，但 0.377 tok/s 和不足 1 GiB
的短输入余量不适合作为日常默认。

运行 Chapter 36 的工具调用闭环（RTX 5080 16 GiB 上用 Qwen3-4B 验收）：

```bash
julia --project=. --startup-file=no scripts/run_qwen3_tool_loop.jl \
  /path/to/Qwen3-4B/<revision> \
  --variant qwen3_4b --revision <revision> \
  --out benchmark_results/chapter36/tool_loop_trace_run1.jsonl \
  --summary benchmark_results/chapter36/tool_loop_summary_run1.json
```

默认任务集是冻结的 20 题（8 题算术、6 题目录列举、6 题文件读取），文件系统工具被限制在
`--sandbox` 指定的根内。每个 model turn 写一行 JSONL：prompt sha256、prompt token 数、
generated ids、原始 completion、合法性判定、工具调用与返回、prefill/decode 秒数。
`greedy` 下两次独立进程运行的全部 turn 逐位相同。

也可以直接组装工具并渲染官方 tools prompt：

```julia
registry = default_agent_tools(pwd())
prompt = apply_qwen3_chat_template(
    tokenizer,
    [(role="user", content="1+2?")];
    tools=qwen3_tool_specs(registry),
)
calls = parse_qwen3_tool_calls(completion)
result = invoke_agent_tool(registry, first(calls.calls))
```

`tools`、`tool` 角色与 `tool_calls` 要求 tokenizer 携带官方 Qwen3 `chat_template`
（sha256 `a55ee1b1…74d8`，六个 dense 尺寸一致），其他模板一律 fail closed。

查看或严格选择 Qwen3 dense family member：

```julia
for spec in qwen3_dense_specs()
    println(spec.model_id, ": ", qwen3_dense_parameter_count(spec))
end

bundle = load_hf_qwen3_bundle(
    "/path/to/Qwen3-4B";
    variant=:qwen3_4b,
    revision=qwen3_dense_spec(:qwen3_4b).revision,
    max_seq_len=256,
)
```

`variant` 会校验所有架构 shape，但不会下载文件。0.6B—32B 六个 dense
尺寸均已完成真实权重逐层 parity（8B—32B 使用流式验证）；完整 tokenizer
到 text-generation reference 仍以 0.6B 为主，不能把两种验证口径混写。

运行 Qwen3-Embedding-0.6B 的最小 notes 语义检索：

```bash
julia --threads=8 --project=. --startup-file=no \
  examples/qwen3_embedding_memory.jl \
  /home/ubuntu/models/modelscope/Qwen/Qwen3-Embedding-0.6B
```

也可以直接构建和查询内存索引：

```julia
bundle = load_hf_qwen3_embedding_bundle(
    "/path/to/Qwen3-Embedding-0.6B";
    max_seq_len=256,
)
memory = build_qwen3_semantic_memory(
    bundle,
    ["KV cache 避免重复计算历史 token。", "MRL 支持截取 embedding 前若干维。"];
    dimension=512,
)
hits = search_qwen3_semantic_memory(
    bundle,
    memory,
    "如何减少增量解码的重复计算？";
    top_k=1,
)
```

### 分批建库与多查询检索

沿用上面的 `bundle`。设置 `batch_size` 可以限制单次模型前向处理的文本数量，减少长短文本混排时的填充开销。省略时仍将全部文本放入一个批次。索引保留所有归一化向量，检索会遍历全部文档。

```julia
documents = ["KV cache 复用历史注意力状态。", "MRL 支持截取向量。", "RoPE 编码位置。"]
memory = build_qwen3_semantic_memory(
    bundle, documents; metadata=["推理", "检索", "位置"], dimension=512, batch_size=2,
)
queries = ["解码时怎样复用历史信息？", "如何缩短向量？"]
groups = search_qwen3_semantic_memory(bundle, memory, queries; top_k=2, batch_size=1, min_score=0.5)
for (query, hits) in zip(queries, groups)
    println(query, " → ", isempty(hits) ? "无匹配" : first(hits).text)
end
```

- `min_score` 可省略。显式设置时保留分数大于或等于阈值的命中，阈值范围为 `[-1, 1]`。无命中的查询保留空列表。持久记忆的上下文构造接口在这种情况下返回 `nothing`。
- 传入单条字符串仍返回一组命中。传入字符串向量时按输入顺序返回多组，重复查询也会保留。不同填充长度可能带来 BF16 末位差异。
- 已有查询向量时，`retrieve_qwen3_semantic_memory(memory, Q; top_k=2)` 接受 `(向量维度, 查询数)` 矩阵。每列使用与单查询相同的 Float32 计算，复用一行分数缓冲区。同分按文档原序排列，每组命中的元数据独立。
- [持久记忆](notes/episodes/episode07_agent_closed_loop/chapter39_persistent_semantic_memory.md) 的 `build_agent_memory_index`、`search_agent_memory` 和 `retrieve_agent_memory` 支持相同的批处理方式。日志格式与指纹算法保持不变。

本地复现 CPU 基准可运行 `OPENBLAS_NUM_THREADS=1 julia --startup-file=no --project=. benchmarks/cpu_generation_memory.jl`。脚本使用小型分词器和合成输入，报告预热后的耗时与内存分配中位数。将参数 `--project=.` 指向已安装依赖的旧版检出目录即可用同一脚本对照。模型级 Python 对照依赖见 `requirements/week22-reference.txt`。

### GPT-2 与 XLA 示例

加载冻结的 GPT-2 124M 并执行 greedy generation：

```julia
bundle = load_hf_gpt2_bundle(
    "/home/yj/models/huggingface/openai-community/gpt2/607a30d783dfa663caf39e06633721c8d4cfcd7e";
    revision="607a30d783dfa663caf39e06633721c8d4cfcd7e",
    max_seq_len=256,
)
result = generate_hf_text(
    bundle,
    "The meaning of life is";
    strategy=:greedy,
    cache=:dynamic,
    max_new_tokens=8,
)
```

没有 NVIDIA GPU 时可以尝试 XLA CPU 后端：

```bash
LIFEAI_XLA_BACKEND=cpu julia --project=. examples/minigpt.jl
```

对比 CPU、CUDA GPU、XLA+CPU 和 XLA+GPU 的训练与 KV Cache 推理性能：

```bash
./scripts/benchmark_week03.sh
```

脚本会分别记录首编译/首次执行、post-compile warm-up 和 steady-state 指标，并保留逐 iteration 原始耗时，生成 TSV 原始数据与 Markdown 汇总。默认使用 3 个 warm-up step 和 30 个正式样本，避免一次性 runtime settling 扭曲 p90。配置项和指标口径见 [`Chapter 03 四后端性能对比`](notes/episodes/episode01_transformer_and_training_foundations/chapter03_reproducible_training.md#四后端性能对比)。

其中 XLA+GPU 会额外对比 no-cache、dynamic KV Cache 和 static KV Cache，并报告不同 shape 导致的 executable 数量与 cold compilation 总成本。

运行 Chapter 04 的五配置 CPU 对照，以及 baseline / modern 四后端 benchmark：

```bash
./scripts/benchmark_week04.sh
```

该脚本使用三个固定 seed 汇总短程 validation 结果，并将 cold compile、warm-up 与 steady-state 性能分开记录。实验用于验证组件可归因性和后端兼容性，不代表真实模型质量排名。

## Inkling 2 Mini

官方 checkpoint 可直接用于 `scripts/run_inkling2_mini.jl`。24 组 decoder 权重执行 48 次层访问，每次访问各自维护 KV 和短卷积历史。默认 `packed` 后端在 CUDA 上使用 NVFP4/MXFP8 压缩权重直接解码，预填充时仅临时展开命中的专家供 BF16 分组 GEMM 使用。预填充默认每块 512 token。[官方权重](https://huggingface.co/thinkingmachines/Inkling-2-Mini)

```bash
MODEL_DIR=/jfs/application/user/bgl/models/huggingface/thinkingmachines/Inkling-2-Mini
julia --project=. scripts/run_inkling2_mini.jl "$MODEL_DIR" \
  --device cuda --reasoning-effort none --prompt '用一句话解释分组查询注意力。'
julia --project=. scripts/run_inkling2_mini.jl "$MODEL_DIR" \
  --device cuda --image /path/to/image.png --reasoning-effort none \
  --prompt '这张图片的主色是什么？'
```

可以重复传入 `--image`。使用 `--expert-backend bf16` 可让展开后的 BF16 专家常驻显存，`--expert-backend reference` 可运行 Float32 专家参考实现。CLI 以 JSON 返回 `text`、`token_ids` 和带协议标记的 `raw_text`。Julia 调用入口为 `load_hf_inkling2_mini`、`load_hf_inkling2_tokenizer` 和 `generate_inkling2`，token ID 从 1 开始。逐步推理可用 `Inkling2MiniCache` 与 `inkling2_forward!`，回归测试位于 [test/test_inkling2_mini.jl](test/test_inkling2_mini.jl)。

可选原生专家后端适用于 Linux x86-64 的 SM120 CUDA 设备。Julia 调用 `load_hf_inkling2_mini` 时传入 `expert_backend=:native` 和 `native_library_dir`。需在当前项目的 `LocalPreferences.toml` 中设置 CUDA 阻塞同步，并以单 Julia 线程启动。

```toml
[CUDACore]
nonblocking_synchronization = false
```

```bash
PROMPT=$(cat /path/to/long-prompt.txt)
julia --threads=1,0 --project=. scripts/run_inkling2_mini.jl "$MODEL_DIR" \
  --device cuda --expert-backend native --native-library-dir "$BUNDLE_DIR" \
  --prefill-chunk 128 --reasoning-effort none --prompt "$PROMPT"
```

`BUNDLE_DIR` 指向包含七个已校验动态库的本地目录。加载时会检查 ELF 文件 SHA-256、TVM FFI 和 CUDA Runtime 版本。文件名与校验清单位于 [原生绑定](ext/inkling2_native_ffi.jl)。已验证的运行库来自 TVM FFI 0.1.11、CUDA Runtime 13.0.96、FlashInfer 0.7.5.post1 的 CUDA 13.0 SM120F 产物，以及 SGLang 提交 `4242aeb87ac0f1a5e9174f148995e18281016e41` 的 Inkling 2 路由与量化内核。

原生专家内核用于 **128 和 512-token** 预填充分块。其余分块和单 token 解码使用 packed。原生分块采用 BF16 激活及 NVFP4/MXFP8 量化，浮点结果可能与 packed 有差异。默认后端为 packed。

Packed CUDA 长提示词可向 `generate_inkling2` 或 `Inkling2MiniCache` 传入 `prefill_expert_cache_bytes=12 << 30`，CLI 对应 `--prefill-expert-cache-bytes 12884901888`。预算默认是 0，控制同一请求中跨块保留的 BF16 专家权重字节数，并受当前 CUDA 显存余量约束。每个启用复用的分块为 16–512 tokens，并在开始时根据可用显存调整新权重的留存额度。生成入口在预填充结束后释放这些权重，逐步推理在重置或首次单 token 前向时释放。启用后如遇 CUDA 显存不足，释放已保留的权重并重试当前分块，本次预填充改用临时展开。

在 DSW 的 RTX PRO 5000 Blackwell 上，官方权重通过 SHA-256 校验。真实文本和图像问题分别生成 `Paris` 和 `Red`，EOS 前的 36 和 41 枚贪心生成 token 与 Transformers 5.24.1 BF16 逐枚一致。缓存续写与整段重算的最大 logits 差分别为 `2.00e-5` 和 `4.01e-5`。小型 checkpoint 的 25 项回归通过。

[优化前的同卡基准数据](benchmark_results/inkling2_mini/summary.json)记录了 RTX PRO 5000 72GB 上 32、128、512-token 文本输入的三次测量。Julia Float32 解码为 3.95–4.16 tok/s，Transformers 5.24.1 BF16 为 9.78–10.59 tok/s。512-token 一次预填充分别为 2.510 秒和 0.232 秒。加载后常驻显存分别为 22.15 GiB 和 49.71 GiB。复现入口为 `scripts/benchmark_inkling2_mini.jl` 和 `scripts/benchmark_inkling2_mini.py`。

CUDA 优化后，默认 `packed` 在三组短请求上达到 20.87–26.73 tok/s。512-token 预填充从 2.510 秒降至 0.425 秒，同卡 Transformers BF16 为 0.232 秒。一次预填充加 32 次缓存解码的总前向耗时比 Transformers 缩短 44%–56%。常驻 `bf16` 在 32、128 token 的预填充分别耗时 0.082、0.123 秒，512 token 为 0.374 秒。两种优化后端均复现了文本与图像烟测的完整贪心 token 序列。[逐次测量与对照](benchmark_results/inkling2_mini/optimization.json)

全局 KV 缓存按需扩容，CUDA 注意力直接按步幅读取有效前缀。同一张卡以 512 token 分块预填充 8,192 token 后，16 次缓存解码吞吐从 12.82 到 17.39 tok/s，累计 CUDA 分配从 20.22 到 12.15 GB。512、4,096 和 8,192-token 输入的预填充与解码端点 logits 全部一致。[逐次测量](benchmark_results/inkling2_mini/long_kv_cache.json) [复现脚本](scripts/benchmark_inkling2_long_cache.jl)

滑窗 KV 缓冲区现在复用已分配的空间，缓冲区用满时才迁移保留的历史。对 8,192-token 输入，16 次缓存解码吞吐从 17.67 到 26.23 tok/s，累计 CUDA 分配从 12.15 到 1.84 GB。三种输入长度的预填充和解码端点 logits 逐值一致。[滑窗缓存基准](benchmark_results/inkling2_mini/sliding_kv_cache.json)

预填充的专家权重展开按活跃专家分组。相邻权重在保留原缩放和舍入顺序后合并写入 BF16 缓冲区。同进程交错测量的 512-token 预填充中位数由 0.496 秒降到 0.442 秒。32、128、512-token 的末位置 logits 逐位一致。[预填充剖析与基准](benchmark_results/inkling2_mini/prefill_expert_staging.json)

Packed 预填充在每次前向中复用一块按需扩展的 BF16 权重展开区。同进程 512-token 基准中，累计 CUDA 分配从 101.39 GB 降至 25.42 GB，前向耗时中位数由 0.424 到 0.396 秒。三种输入长度的末位置 logits 逐位一致。[预填充工作区基准](benchmark_results/inkling2_mini/prefill_workspace.json)

循环层共用上一轮归一化后的残差栈，单例维度直接重塑。滑窗控制器复用输入的无权重归一化结果。512-token 输入的预填充中位数由 0.490 变为 0.478 秒，后续 16 步解码吞吐由 27.08 变为 26.99 tok/s。预填充及解码端点的 logits 逐位一致，并对 32-token 输入核验了全部位置。[残差混合基准](benchmark_results/inkling2_mini/residual_mixing.json)

CUDA 残差准备沿用原 Float32 归约，直接写入 GEMM 所需的稠密布局。同进程 512-token 预填充中位数从 0.470 变为 0.424 秒，累计 CUDA 分配从 24.19 变为 21.02 GB。预填充和解码端点的 logits 逐位一致。[CUDA 残差准备基准](benchmark_results/inkling2_mini/fused_residual_prepare.json)

CUDA 控制器直接写入归一化后的拼接布局。NVFP4 权重按量化比例块展开，每个线程处理相邻八个压缩字节。同进程 512-token 预填充中位数从 0.427 变为 0.387 秒，单独启用控制器融合时为 0.401 秒。三条路径的预填充和解码端点 logits 逐位一致。[控制器与专家展开基准](benchmark_results/inkling2_mini/prefill_controller_staging.json)

循环层在一次 256–512 token 前向中按需展开命中的专家，并在同次前向的后续轮次复用。512-token 预填充中位数从 0.382 降到 0.359 秒，实测保留的 BF16 缓冲区为 14.6–19.6 GiB。独立采样的整卡显存峰值从 36.4 变为 50.6 GiB。两段 512-token 预填充和随后的解码 logits 逐位一致。[循环层专家权重复用基准](benchmark_results/inkling2_mini/prefill_expert_retention.json)

CUDA 多 token 前向在同一组残差块上复用稠密残差栈，每层只重新归一化当前输入。512-token 预填充中位数从 0.262 变为 0.262 秒，累计 CUDA 分配从 41.46 变为 40.05 GB。采用默认 GC 调度时，512-token 预填充中位数为 0.355 秒。同卡重新测量的 Transformers BF16 预填充为 0.231 秒。固定 16 token 续写时，Julia 和 Transformers 分别为 29.78 和 10.61 tok/s。[残差栈复用与 Transformers 基准](benchmark_results/inkling2_mini/prefill_residual_workspace.json)

CUDA 在每次多 token 前向内复用 QK 分数和相对位置偏置两块缓冲区。512-token 固定专家暂存预算对照中，累计 CUDA 分配从 40.05 变为 36.50 GB。8,192-token 分块预填充中位数从 4.771 变为 4.839 秒，累计 CUDA 分配从 569.81 变为 551.10 GB。预填充和解码端点 logits 逐位一致。[注意力缓冲区复用基准](benchmark_results/inkling2_mini/prefill_attention_workspace.json)

Packed 专家路径在同次预填充内复用两块 BF16 缓冲区和路由元数据。512-token 固定专家暂存预算下，累计 CUDA 分配从 36.50 变为 33.35 GB。默认 GC 下，512-token 预填充中位数从 0.366 变为 0.364 秒，8,192-token 分块预填充从 5.046 变为 4.922 秒。预填充和解码端点 logits 逐位一致。[专家中间缓冲区复用基准](benchmark_results/inkling2_mini/prefill_routed_workspace.json)

Packed 专家预填充在每次分组 GEMM 中批量上传地址表，并复用主机路由数组、GEMM 参数和专家 ID 缓冲区。512-token 固定专家暂存预算下，CUDA 分配次数从 5219 变为 4837。默认 GC 下，512-token 预填充中位数从 0.344 变为 0.358 秒，8,192-token 分块预填充从 4.928 变为 4.873 秒。预填充和解码端点 logits 逐位一致。[分组 GEMM 提交基准](benchmark_results/inkling2_mini/prefill_submission_workspace.json)

循环专家的 BF16 权重在各自最后一次分组乘法提交后排入同一 CUDA 流释放。512-token 固定专家预算下，进入后续层时仍保留的权重从 19.62 变为 0.00 GiB，独立 NVML 采样的整卡峰值从 49.68 变为 47.83 GiB。默认 GC 下，512-token 预填充中位数从 0.355 变为 0.361 秒，8,192-token 分块预填充从 4.937 变为 4.885 秒。8,192-token 独立采样的整卡峰值从 54.33 变为 58.21 GiB。预填充和解码端点 logits 逐位一致。[专家权重驻留基准](benchmark_results/inkling2_mini/prefill_retained_lifetime.json)

8,192-token 后续块的专家权重预算扫描中，12 GiB 上限使整卡显存峰值从 58.18 下降到 49.24 GiB，默认 GC 下的预填充中位数从 4.581 增加到 4.883 秒。各档预填充和解码端点 logits 逐位一致。默认继续采用自适应预算。[专家权重预算扫描](benchmark_results/inkling2_mini/prefill_retention_budget_sweep.json)

单 token packed CUDA 解码复用预填充的 E2M1/E4M3 Float32 位解码。512-token 上下文后固定 32 步解码的吞吐从 30.24 升至 31.93 tok/s。32、512 和 8,192-token 上下文的逐步 logits 均逐位一致。[Packed 解码基准](benchmark_results/inkling2_mini/packed_decode_values.json)

同卡真实权重对照采用 SGLang 原生 NVFP4/MXFP8 与 FA4 eager。512-token 固定输入下，Julia 和 SGLang 的预填充中位数分别为 462.54 和 56.54 ms，随后固定 32 步的解码吞吐分别为 32.35 和 36.57 tok/s。[同卡 SGLang 基准](benchmark_results/inkling2_mini/sglang_sm120_eager.json)

512-token 受控 CUPTI 采样中，专家权重展开和 BF16 分组矩阵乘法分别占 57.8 和 72.9 ms。同一输入的不带 profiler 的预填充中位数为 232.3 ms。[预填充 CUPTI 分解](benchmark_results/inkling2_mini/prefill_cupti.json)

原生 NVFP4、MXFP8、GPU 路由和拆分精度数据来自独立实验脚本。

SM120 原生 NVFP4 预填充原型由 Julia 直接调用 FlashInfer/SGLang 内核。512-token 受控预填充中位数从 228.41 降至 126.68 ms。512-token 的预填充和后续固定 16 步解码端点 top-1 一致，预填充 Float32 logits 的相对 L2 误差为 12.06%。[原生 FP4 原型基准](benchmark_results/inkling2_mini/native_fp4_prefill_prototype.json)

原生 MXFP8 补齐剩余四层，512-token 受控预填充从 126.98 降到 114.21 ms，端点 logits 相对于混合 FP4/BF16 基线的 L2 误差为 2.29%。全局 TF32 达到 87.95 ms，预填充 logits 相对于 FP4 原型的 L2 误差为 37.0%。跨两块和 37-token 尾块的对照已记录。[原生混合精度基准](benchmark_results/inkling2_mini/native_mixed_prefill.json)

在同一原型中，GPU 与 CPU 生成的路由元数据通过 56 项逐位核对。512-token 受控预填充从 114.01 变为 112.35 ms，三个输入的分块端点和后续固定 16 步解码逐位一致。[GPU 路由基准](benchmark_results/inkling2_mini/native_device_routing.json)

受控 512-token 投影对照中，GPU 路由 FP32 基线为 112.03 ms，单次 GEMM 的 BF16 三分量方案为 99.58 ms，FP16 双分量方案为 95.94 ms。两种方案的端点 logits 相对 L2 分别为 20.215% 和 30.315%。[拆分激活投影基准](benchmark_results/inkling2_mini/wide_attention_projection.json)

CUDA 注意力在写入 head 布局时完成 Q/relative 裁剪，并将输出布局转换与 sigmoid 门控合并。512-token 受控预填充中，packed 路径为 231.35→226.07 ms，混合原生原型为 112.86→107.97 ms。真实权重逐位对照覆盖 8,192 位置缩放边界。[注意力投影融合基准](benchmark_results/inkling2_mini/fused_attention_projection.json)

CUDA 预填充的循环控制器直接读取跨步消息列，共享滑窗 K/V 卷积直接读取打包投影。512-token 受控 GC 下，packed 路径为 225.96→221.33 ms，混合原生原型为 107.51→101.83 ms。默认 GC 下分别为 233.98→229.66 ms 和 107.30→109.62 ms。两条路径的累计 CUDA 分配在受控 GC 下均减少 512 MiB。真实权重对照中的 logits 与 K/V 卷积历史尾部逐位一致。[跨步读取基准](benchmark_results/inkling2_mini/strided_prefill_consumers.json)

全局注意力的 Q/K/V 残差混合直接读取跨步列，RMS 使用各 token 对应的权重。512-token 预填充省去 24 次切片复制，受控 GC 下累计 CUDA 分配减少 108 MiB。Packed 默认 GC 下为 229.67→228.84 ms，混合原生原型受控 GC 下为 102.97→101.92 ms。真实权重的 logits 与卷积历史逐位一致。[全局 Q/K/V 混合与 FP32 投影筛选](benchmark_results/inkling2_mini/global_qkv_mix_views.json)

Packed NVFP4 专家展开做了两项真实权重实验。双通道 FP16 展开保留 Float32 因子缩放和 BF16 舍入，512-token 受控预填充为 219.51→219.35 ms。关闭专家驻留后，在相同双缓冲下对照串行与辅助流展开，512-token 受控预填充为 259.17→259.34 ms，额外暂存峰值约 645 MiB，CUPTI 记录到 45.69 ms 的核函数重叠。两项实验的预填充和固定解码 logits 均逐位一致。[NVFP4 专家展开实验](benchmark_results/inkling2_mini/packed_nvfp4_staging_experiments.json)

从清理后的显存池起跑，8,192-token 分块预填充的默认中位数为 4.149 秒。设同样的 12 GiB 预算时，每块重展开和跨块复用分别为 4.307 和 4.275 秒。20 GiB 跨块预算为 3.835 秒。整卡显存采样峰值按默认、12 GiB 跨块和 20 GiB 跨块依次为 55.14、45.36 和 53.71 GiB。逐位对照覆盖 8,227-token 的不等长分块和后续固定 16 步。[跨块专家权重缓存基准](benchmark_results/inkling2_mini/prefill_cross_chunk_expert_cache.json)

跨块缓存现在会在每块开始时调整可新增的权重预算。8,192-token 对照将首块可用显存控制在 17 GiB，随后释放占用。逐块调整使后续分块耗时从 4.111 降到 3.604 秒，累计展开量从 916.09 降到 393.72 GiB。请求末尾的缓存用量从 4.43 变为 19.62 GiB。8,227-token 分块、固定 16 步解码和卷积历史均与之前结果逐位一致。[显存变化对照](benchmark_results/inkling2_mini/prefill_adaptive_expert_budget.json)

可选原生专家后端已在真实 checkpoint 上复现原型的逐位输出。同进程共享权重对照中，128-token 受控预填充由 179.22 降到 54.91 ms，512-token 由 212.22 降到 100.89 ms。已记录的同卡 SGLang eager 512-token 对照为 56.54 ms。验证覆盖 1,061-token 混合分块、16 步固定解码、请求隔离和 CLI。[原生专家后端基准](benchmark_results/inkling2_mini/native_expert_backend.json)

可在同一张卡上用固定 token 比较 Packed 和 Native，分别记录预填充、固定续写解码和加载后显存。两个进程使用相同的 Julia 参数与 CUDA 阻塞同步设置。

```bash
python scripts/benchmark_inkling2_mini.py fixtures "$MODEL_DIR" fixtures.json
julia --startup-file=no --threads=1,0 -O1 --project=. scripts/benchmark_inkling2_mini.jl \
  "$MODEL_DIR" fixtures.json packed.json packed
julia --startup-file=no --threads=1,0 -O1 --project=. scripts/benchmark_inkling2_mini.jl \
  "$MODEL_DIR" fixtures.json native.json native --native-library-dir "$BUNDLE_DIR"
```

比较 `median_prefill_s` 可见 128 和 512-token 原生预填充的耗时变化。32-token 输入、`median_chunk32_prefill_s` 所测的 32-token 分块以及后续单 token 解码均走 Packed 路径。

原生路由直接生成零基专家 ID。DSW 的 CUPTI 采样在 128 和 512-token 输入上各记录到少 48 次 CUDA 内核启动，在 1,061-token 混合分块输入上少 96 次。32、128、512 和 1,061-token 输入的预填充、固定 16 步解码和缓存指纹均与各自的历史结果逐位一致。

官方 1M 上下文上限与 MTP 推测解码留待单独验证和接入。

## Flint：原生推理与权重量化

当前 DSW 的 Julia 路径、`-O1` 编译参数及运行命令见 [Flint DSW 说明](notes/flint_dsw.md)。

支持 [Flint](https://huggingface.co/RecursiveSI/flint) 和 [Flint 1.1](https://huggingface.co/RecursiveSI/flint-v1.1) 的 Hugging Face
safetensors 检查点。两个版本共享架构和聊天模板。实现按官方 [Transformers 参考代码](https://github.com/huggingface/transformers/blob/main/src/transformers/models/flint/modeling_flint.py)
对齐：前两层 dense SwiGLU，后续 sigmoid top-k MoE 与无门控共享专家，
逐头 Q/K RMSNorm，带 learned sink 的注意力，以及只在滑窗层应用的 RoPE。
Flint 的 Q 投影维度可以大于 hidden size。全局层不应用 RoPE。

```bash
# 先将官方检查点下载到有足够空间的位置（原始权重约 80 GB）
hf download RecursiveSI/flint --local-dir /path/to/flint

# 在当前项目环境生成 INT4 产物；也支持 int8 与 INT4 mse 校准
julia --project=. scripts/quantize_flint.jl /path/to/flint /path/to/flint-int4 int4 128

# 直接加载保存的产物，执行带 KV cache 的 CUDA 推理
julia --project=. scripts/run_flint.jl /path/to/flint-int4 \
  --device cuda --prompt '写一个 Julia 二分查找函数。' --max-new-tokens 128

# 也可从原始检查点边加载边量化，或选择 --scheme float / int8
julia --project=. scripts/run_flint.jl /path/to/flint \
  --scheme int4 --group 128 --device cpu --temperature 0
```

Julia 接口：

```julia
using LifeAI
bundle = load_hf_flint_quantized("/path/to/flint"; scheme=:int4, group=128)
tokenizer = load_hf_flint_tokenizer("/path/to/flint")
result = generate_flint(bundle, tokenizer,
    [(role="user", content="你好")]; max_new_tokens=64, temperature=0)
println(result.text)
save_flint_quantized("/path/to/flint-int4", bundle)
restored = load_flint_quantized("/path/to/flint-int4")
```

`load_hf_flint_model` 为浮点权重加载入口；`hf_flint_forward` 接受一条非空的
**1-based** token ID 向量，返回 `(vocab_size, sequence_length)` logits。
可传入 `FlintKVCache(model)` 做分块 prefill 或逐 token decode。
`generate_flint_tokens` 默认以 4096 tokens 分批预填充，`on_prefill(processed,total)`
回报进度；CUDA 全注意力 KV 按请求预算预留，长注意力临时内存有固定上限。
滑窗 KV 仅保留后续计算需要的历史，全局层保留完整历史；`reset_flint_cache!`
用于新会话。`generate_flint_tokens` 返回新增 token（含命中的停止 token）。
原始 HuggingFace 配置中的 ID 仍为 0-based。

量化支持逐输出通道 INT8、按输入维分组的对称 INT4，以及下节说明的 NVFP4。
INT4 默认 group=128；嵌入、router、norm、sink 保留浮点。支持 INT4 `calibration=:mse`
权重重建误差校准。保存目录有版本化 manifest 和 SHA-256 校验，逐 tensor
加载/保存，避免同时保留整份浮点与量化模型。输出目录必须不存在。

参考推理路径使用 Float32 运算，量化权重按当前投影临时反量化。
NVFP4 还提供下述原生 FP4 GEMM 路径。INT4/INT8 采用反量化计算。
Julia 聊天接口支持 system、developer、user、assistant 和 tool 消息，以及 `reasoning_content` 和 OpenAI 格式的 `tools`、`tool_calls` 历史。将 `tools` 传给 `generate_flint` 时，结果包含原始文本以及解析后的 `content`、`reasoning_content` 和 `tool_calls`。也可单独使用 `parse_flint_response`。

```bash
# 独立 NumPy 数值参考、滑窗边界、量化、保存恢复与输入校验
julia --project=. -e 'include("test/flint/test_flint.jl"); include("test/test_flint_quantization.jl"); include("test/test_flint_io.jl")'
# 需 CUDA，验证 float / INT8 / INT4 与 CPU logits 及生成结果一致
julia --project=. scripts/verify_flint_cuda.jl
# 重建 tiny 检查点与独立参考数据（依赖 Python numpy）
python3 scripts/export_flint_reference.py
```

### Flint NVFP4

可直接加载 [Flint 1.1 官方 NVFP4 权重](https://huggingface.co/RecursiveSI/flint-v1.1-nvfp4)（约 22.9 GB）。
`load_hf_flint_nvfp4` 和 CLI 保留官方 E2M1 打包字节以及 E4M3、FP32 缩放值。CLI 自动识别官方 ModelOpt 检查点。

```bash
hf download RecursiveSI/flint-v1.1-nvfp4 --revision cfe46781e18094d2cd010f043dafb67c280e6ff1 \
  --local-dir flint-v1.1-nvfp4
julia -O1 --project=. scripts/run_flint.jl flint-v1.1-nvfp4 \
  --device cuda --nvfp4-backend reference --max-new-tokens 128 --prompt '写一个 Julia 二分查找函数。'
```

`reference` 执行 W4A16 权重量化路径。Blackwell 可用 `--nvfp4-backend native --activation-scaling token`，原生 GEMM 会将激活也量化为 FP4，输出可能有差异。
单 token 解码会复用原生 NVFP4 专家投影缓冲区，DSW 四档输入的解码吞吐中位数提高了 33.2%–78.5%。[解码对照](notes/flint_dsw.md#flint-11-single-token-expert-decode)

多 token 预填充会在各路由专家间复用打包后的激活。后续 DSW 同进程对照中，8K 输入加 32 步解码的总耗时中位数从 13.424 秒降至 6.612 秒，四档输入的 132 个完整词表向量逐位一致。[预填充对照及复现方法](notes/flint_dsw.md#flint-11-routed-expert-prefill)

小规模 top-k 路由会保留并列分数的专家顺序。单独切换路由算法的同卡对照中，8K 预填充的中位耗时从 6.686 秒降至 4.197 秒。[路由对照和 1K 复测](notes/flint_dsw.md#flint-11-stable-top-k-routing)

BF16 权重的归一化按 CUDA.jl 原有顺序求和，实测单步解码的内存池分配从 1,358 次降至 865 次。继续合并查询和键的归一化与旋转位置编码后，分配降至 795 次，4K 和 8K 输入的预填充中位耗时分别缩短 18.2% 和 19.8%。[归一化与位置编码对照](notes/flint_dsw.md#bf16-weight-rmsnorm-during-flint-11-decode)

单 token 原生解码在同一次前向的各层间复用注意力缓冲区，直接读取嵌入并合并残差归一化。DSW 单步内存池分配由 795 次降至 208 次。1K 输入加 32 步解码的 12 轮复测总耗时中位数缩短 3.3%，各档提速有差异。[工作区与复测](notes/flint_dsw.md#single-token-attention-workspace)

随后复用路由与专家合并所需的缓冲区，单步内存池分配从 208 次降至 23 次。四档解码吞吐中位数变化为 −0.16% 至 +1.98%。[逐档计时和 CUDA 追踪](notes/flint_dsw.md#single-token-router-and-expert-merge-buffers)

SM120 上的 Flint 1.1 原生单 token 解码自动合并专家投影。DSW 实测四档解码吞吐中位数为 67.6–73.9 token/s，相比独立投影提高 44.7%–56.9%。使用 `--grouped-decode off` 可切回独立投影。[分组内核与逐位验证](notes/flint_dsw.md#grouped-sm120-expert-decode)

在上述分组配置上可用 `--routing device` 开启显卡路由。相同权重下，DSW 四档解码吞吐中位数提高 24.9%–40.3%，每步从显卡回传路由数据的次数从 47 次降至 1 次。默认值为 `host`，多 token 预填充保持原路径。[显卡路由、异常处理与计时](notes/flint_dsw.md#device-routing-for-sm120-decode)

Flint 的单 token 注意力在 128 维头、4 个 KV 头和 4 或 32 个查询头时并行处理每个分区内的多组键。官方模型同卡对照中，四档解码吞吐中位数提高 36.7%–56.5%，8K 输入时从 66.97 提高到 104.78 token/s。[完整计时和逐位验证](notes/flint_dsw.md#parallel-split-k-for-one-query)

在 DSW 上运行官方 Flint 1.1 NVFP4 权重时，可按下面的配置同时使用单份存储、逐 token 缩放和显卡路由。模型目录由 `MODEL_DIR` 指定。默认关闭 CUDA 图重放。使用 `--cuda-graph on` 可单独测试建图和重放开销。[分块读取](notes/flint_dsw.md#bounded-checkpoint-staging) · [缓冲区复用](notes/flint_dsw.md#reusing-host-buffers-across-projections) · [图重放](notes/flint_dsw.md#request-local-cuda-graphs)

```sh
julia -O1 --project=. scripts/run_flint.jl "$MODEL_DIR" --device cuda \
  --portable-device reconstruct --float-dtype bf16 --activation-scaling token \
  --routing device --temperature 0 --max-new-tokens 128 --prompt "请简述四季更替的原因。"
```

启动本地文本 HTTP worker 时可用 `scripts/run_flint_server.jl flint-v1.1-nvfp4 --model-id RecursiveSI/flint-v1.1`。原生 worker 默认把官方打包副本和 GEMM 重排副本保留在 GPU，可用 `--portable-device cpu` 将打包副本放在主机内存。使用 `--portable-device reconstruct --float-dtype bf16` 可直接读取官方文件，仅保留一份原生布局，导出时再逐张量恢复。在相同 BF16 配置下，DSW 实测推理前的常驻显存从 43,414 MiB 降至 22,192 MiB。[加载与导出校验](notes/flint_dsw.md#single-copy-native-nvfp4-import) 结构化工具调用通过 Julia API 使用。

使用 `scheme=:nvfp4` 或命令行 `--scheme nvfp4`。此模式采用 NVIDIA NVFP4
的 E2M1 数值、每 16 个连续输入维元素一个 E4M3FN 缩放因子，以及每张权重
一个 Float32 全局缩放因子；参见 [NVIDIA NVFP4 文档](https://nvidia.github.io/TransformerEngine/features/low_precision_training/nvfp4/nvfp4.html)。
采用确定性的就近偶数舍入与饱和。非 16 整除的输入维会补零打包，推理时
恢复原始形状；不会改变模型的实际输入维度。

```bash
# group 固定为 16；省略 group 时自动选择 16
julia -O1 --project=. scripts/quantize_flint.jl /path/to/flint /path/to/flint-nvfp4 nvfp4
julia -O1 --project=. scripts/run_flint.jl /path/to/flint-nvfp4 \
  --device cuda --prompt '写一个 Julia 二分查找函数。' --max-new-tokens 128
# 从原始权重直接加载并量化
julia -O1 --project=. scripts/run_flint.jl /path/to/flint --scheme nvfp4 --device cuda
```

```julia
bundle = load_hf_flint_quantized("/path/to/flint"; scheme=:nvfp4)
packed = quantize_nvfp4(randn(Float32, 32, 65))
restored_weight = dequantize_nvfp4(packed)  # 原始 32×65 形状
save_flint_quantized("/path/to/flint-nvfp4", bundle)
```

独立编码、舍入、推理和持久化验证可运行 `julia -O1 --project=. test/test_nvfp4.jl`。

NVFP4 固定使用 `group=16`、`calibration=:maxabs`；显式传入其他值会报错。
INT4 的默认 group 仍为 128，INT4/INT8 原有 API 不变。NVFP4 产物使用
LifeAI 格式版本 2，包含原始形状、编码名称、打包字节、FP8 缩放字节和
FP32 全局缩放的校验信息；读取器继续支持旧版本 1 的 INT4/INT8 产物。

#### 原生 FP4 GEMM

Blackwell CUDA 设备上可将 NVFP4 投影准备为 cuBLASLt 原生 FP4 GEMM。
权重保持打包格式，准备时重排数据和 block scales；每次调用量化激活，
使用 FP4×FP4、Float32 累加和输出。原生路径不会先展开成浮点权重。

```julia
using LifeAI, CUDA
bundle = load_hf_flint_quantized("/path/to/flint"; scheme=:nvfp4, device=CUDA.cu)
native = prepare_flint_nvfp4(bundle)
tokenizer = load_hf_flint_tokenizer("/path/to/flint")
result = generate_flint(native, tokenizer, [(role="user", content="你好")]; max_new_tokens=128)
flint_native_fp4_stats(native) # backend、native_calls、准备缓存和共享 workspace
```

```bash
# CUDA + NVFP4 默认 auto 选择原生路径；也可显式指定
julia -O1 --project=. scripts/run_flint.jl /path/to/flint-nvfp4 \
  --device cuda --nvfp4-backend native --prompt '你好'
# 保留权重反量化参考路径
julia -O1 --project=. scripts/run_flint.jl /path/to/flint-nvfp4 \
  --device cuda --nvfp4-backend reference --prompt '你好'
julia -O1 --project=. scripts/verify_flint_nvfp4_native.jl
julia -O1 --project=. scripts/benchmark_flint_nvfp4_native.jl --quick
```

原生计算会量化激活（W4A4），所以与保留浮点激活的参考路径（W4A16）不等价。
激活的全局缩放按每次调用计算，因此分块 prefill 与逐 token decode 也可能有
额外舍入差异。验证脚本使用同样激活量化边界的独立参考。
准备缓存会额外占用显存；workspace 在同一 CUDA context 中共享且有界。
原始权重变更后需重新准备。保存 native bundle 仍导出可移植 NVFP4 产物，
加载后按需重新准备。CPU 使用参考路径；不支持原生 FP4 的 GPU/runtime
应显式选择 reference。具体 GEMM 限制见 [cuBLASLt 文档](https://docs.nvidia.com/cuda/cublas/index.html#cublasltmatmul)。
性能取决于矩阵尺寸和激活量化开销，以本机 benchmark 为准。

### Lumen（流明）：LifeAI Rust 终端

[Lumen](tools/tui/README.md) 是仓库内的 Rust TUI，使用 Ratatui 与 Crossterm。
运行 `./scripts/lifeai chat --model flint`；安装后可使用 `lifeai chat` 或 `lumen`。
旧 `qwen` 命令及 Python TUI 已移除。`Ctrl+T` / `F2` 切换 Qwen 与 Flint，
两个模型分别保留历史、草稿与滚动位置；界面显示加载阶段与流式输出，
支持中文、emoji 字素编辑与多行粘贴。
Flint 使用常驻 NVFP4 原生推理 worker，Qwen 复用 BF16/XLA 服务；
一次驻留一个模型，切换时先释放旧进程的显存。

Flint 已优化分组注意力、共享投影量化、融合归一化/RoPE、KV 复用和设备端
贪心采样：v3 在本机短上下文测得约 31 tok/s，比当时复测基线提高约 61%。
测试条件、数值范围和剩余瓶颈见 [第二轮性能分析](notes/flint_performance_v3.md)，
早期 1.24 → 18 tok/s 的记录见 [第一轮分析](notes/flint_performance.md)。
Flint 服务支持 262144 tokens 总上下文（含模板、历史和预留输出），Lumen 可用
`--file 文本文件` 或 `/load 文件路径` 导入长文，并显示预填充进度。
内存方案、长输入耗时与验收范围见 [256K 上下文说明](notes/flint_context256k.md)。
