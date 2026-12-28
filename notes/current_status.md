# LifeAI.jl 当前状态

## 一句话判断

项目已经形成一个可训练、可生成、可保存恢复、可评估比较，支持现代组件、KV Cache / XLA 路径，并具备版本化 Tokenizer 与文档级无泄漏中文数据管线的 decoder-only GPT；Qwen3 0.6B—32B **六个官方 dense 尺寸全部完成真实权重逐层 parity**，原始 Qwen3-30B-A3B MoE 也完成 61 GB 资产校验、Float32/native BF16 真实 parity，以及 RTX 4090 D 的 40K-capacity BF16 GPU resident/offload session。项目具备镜像 HF 语义的 **native BF16 混合精度推理路径**与可预算的 INT4/INT8/BF16 混合权重量化。Qwen3-Embedding-0.6B 的独立 checkpoint/tokenizer contract、五档 MRL 与 dense exact semantic memory 也已完成真实 BF16 parity。Qwen3-VL-2B-Instruct 现已完成双 registry immutable provenance、625-tensor checkpoint contract、raw image fast processor、content-list chat、vision tower、main/DeepStack visual injection、三轴 mRoPE、完整 28-layer decoder prefill、请求级 dynamic KV baseline、bounded preallocated static KV、单 token decode、可 reset request state 与 greedy image-to-text generation；真实 Float32 RTX 4090 D 的 static/dynamic 四阶段有效 K/V 与 logits bitwise 一致，并保持 Transformers reference 的 greedy token/text strict gate，32-token static 对照减少 `624,820,224` GPU allocated bytes。RTX 4090 D 上，dense 14B mixed RTN 是已实证生成上限；日常 8B BF16 已完成 XLA single-residency 4K greedy 部署与 loopback 常驻 HTTP 服务。30B-A3B 的 global/layer-balanced device cache 现在同时支持 scalar 与 grouped BF16 WMMA 直接消费分散 cache matrices，并有界复用 generation-safe pointer/workspace state；grouped-scattered 对相同 grouped 数值契约逐位一致，在 2/32-token request 相对 active-3D materialization 加速 `10.745× / 6.103×`。智能体侧已有官方 tool protocol、多 step loop、跨请求持久记忆、由环境终态评分并可联合 replay 的确定性 observation/action 闭环，以及 clean successful 环境事件的显式写回、fresh-load exact-spec 检索与无反馈后续执行。

## 2026-12-28 最短路分析、记忆上下文和配对成本

[第 232 章](episodes/episode08_environment_action_loop/chapter232_gridworld_route_profile.md)增加只读的 `gridworld_route_profile`，显示各步候选位置和必经格。3,000 张地图共执行 33,338 次动作，678 次发现必经格是墙，随后距离均高于原先预期或已无路可走。绕行和步数权衡规划按搜索范围选择矩阵或字典，探路与路线分析复用同一套分层判断。

[第十八轮 CPU 实验](cpu_generation_memory.md)按 Float32 高位筛出候选，再用原分数精确选择。4,096 条记忆按 ID 选取 5 条时，临时分配下降 94.2%。配对评估可用 `include_costs=true` 查看各档预算下的总动作变化和共同成功任务的动作变化，区分路线缩短与失败早停。

## 2026-12-27 隐藏边界下的导航与配对评估

[第 231 章](episodes/episode08_environment_action_loop/chapter231_gridworld_interior.md)加入可选的 `prefer_interior`。终点和已确认开放的格子决定地图至少有多少行列。如果这个范围内的路线超出预算，仍可试探外侧。范围偏好默认关闭，明确提供 `known_size` 时直接使用公开边界。固定权衡策略在 8 × 8 地图上新增成功 10 张，在 10 × 10 地图上新增 2 张、失去 6 张。

[第十七轮 CPU 对照](cpu_generation_memory.md)包括抽样候选、分组记忆和按预算的配对统计。用 `paired_comparison(tasks, baseline, variant; action_budgets=(4,6,8))` 可直接比较冻结任务。两参数版本继续允许变体选取基线子集，并拒绝变体中的重复 ID，防止一个任务被反复计分。

## 2026-12-27 公开地图尺寸、分组检索和按预算评估

[第 230 章](episodes/episode08_environment_action_loop/chapter230_gridworld_bounds.md)让探索器、历史观测辅助探索与重试支持显式传入 `known_size`。默认不提供尺寸。上章 6,000 张图中，切换重试策略后失去的 10 个成功案例有 6 个在公开尺寸后恢复。另取 6,000 张新图，始终权衡时成功数从 3,803 增至 3,806，累计动作从 88,892 降至 81,432，也有 16 张图用的动作更多。

[CPU 记录](cpu_generation_memory.md)补充采样分配、每组保留一条记忆的分组排名，以及对已记录的任务按多档动作预算评分。第 42 章检索记忆组的 8 条轨迹中，前 4 步完成 4 条，前 8 步完成 7 条。改变预算后重新规划可能产生不同的轨迹。

## 2026-12-27 为重试探路、复用筛选和多档检索评估

[第 229 章](episodes/episode08_environment_action_loop/chapter229_gridworld_scout.md)在 `run_gridworld_retries` 中加入可选的 `scout_steps` 与 `retry_strategy`。探路只用当前剩余步数，默认关闭。6,000 张新图上，绕行策略开启探路后总尝试从 8,168 降到 8,114，成功数从 3,746 增至 3,747。另一批 6,000 张图单独比较重试切换，首轮权衡、重试绕行比始终权衡少走 922 步，也少完成 6 张。两种设置都保留原默认值。

[CPU 对照](cpu_generation_memory.md)记录稀疏候选抽样、`AgentMemoryFilter` 和多档召回报告。151,936 词表的 top_k=40、top_p=0.95 选词中位耗时从 738 降至 614 微秒，每次多分配 128 字节。4,096 项合成任务的八档检索报告进程 CPU 时间从 69.98 降至 8.26 毫秒。

## 2026-12-27 路线取舍、宿主端选词与配对检验

[第 228 章](episodes/episode08_environment_action_loop/chapter228_gridworld_tradeoff.md)在历史观测探索和重试入口加入可选的 `strategy=:tradeoff`。规划器列出多走几步能少经过多少未知格，按 `unknown_cost` 选择，动作预算只看步数。有完整已知通道的 512 张图上，上一章绕行策略、代价 1、代价 10 分别完成 260、500、512 张。从空白记忆开始的 6,000 张新图上，代价 1 相比上一章首次净增 8 次成功，三次内净减 2 次，仍默认使用 `:frontier`。

[CPU 测试](cpu_generation_memory.md)覆盖贪心和单候选抽样、已读 ID 集合、McNemar 精确检验及单遍学科报告。大词表单候选抽样省去 607,744 字节的概率向量，排除 1,024 个 ID 的整批检索分配下降 45.2%。同时修复了窄整数计数溢出及极小双侧概率的舍入问题。

## 2026-12-27 绕开已知墙体、生成历史窗口和排除已读记录

[第 227 章](episodes/episode08_environment_action_loop/chapter227_gridworld_detour.md)在重试和历史观测探索中加入可选的 `strategy=:detour`。49,152 个小图条件中，三次内到达次数从 11,317 增至 11,320，总移动从 170,322 降至 148,397。1,500 张随机 8×8 地图上，三次内新增 14 张成功、失去 1 张原本能完成的任务。默认策略保持不变。环境观测和事件回放也修复了大整数坐标的解析精度问题。

[CPU 对照](cpu_generation_memory.md)增加词元历史窗口和词频惩罚，支持按记录 ID 排除已读记忆。第二轮排除首轮命中的 80 条记录后，16 个查询仍补满 80 个位置，批量耗时由 2.580 ms 增至 4.639 ms。2,000 题、先导展示 500/1,000 的审核预算反推累计分配减少 99.1%。

## 2026-12-27 保留失败观测、重复惩罚与分组检索优化

[第 226 章](episodes/episode08_environment_action_loop/chapter226_gridworld_retries.md)新增 `run_gridworld_retries`。每次出发重置动作预算，保留同一静态模拟器规格下已经看到的路口。49,152 个条件中，单次预算内可达 11,320 个，首轮到达 9,584 个，最多三次到达 11,317 个。如果允许将预算合并，连续探索可到达 11,364 个。失败观测仅用于这次调用。

[CPU 对照](cpu_generation_memory.md)新增普通和缓存生成的重复惩罚。在 4,096 条合成记忆上，每个主题限取一条的 16 查询检索耗时中位数由 4.470 ms 降至 2.093 ms。8,192 题的 100 档覆盖率评估分配量减少 40.6%，25 档的 CPU 耗时增加约 7.7%。

## 2026-12-27 前瞻探索、推迟停止词元和分组检索

[第 225 章](episodes/episode08_environment_action_loop/chapter225_gridworld_lookahead.md)比较同一组旧观测下的两种探索策略。在三组起终点、每组 2,048 种布局上，启用 `strategy=:lookahead` 后，6 步内到达次数从 1,959 增至 1,971，8 步内从 2,045 增至 2,065。64 步内都完成全部 2,095 个可达任务，其中 25 条路线缩短、6 条变长。默认策略仍为 `:frontier`。

[CPU 对照](cpu_generation_memory.md)覆盖普通生成及两种 KV 缓存的停止 ID 屏蔽、记忆检索分组限额和多档覆盖率计算。200 道固定评分题的 500 档评估耗时中位数从 0.506 ms 降到 0.230 ms，累计分配从 95,488 增至 112,320 字节。默认七档仍沿用原算法。

## 2026-12-27 历史观测辅助探索、生成统计与多样性检索

[第 224 章](episodes/episode08_environment_action_loop/chapter224_gridworld_guidance.md)把已验证的旧观测用于局部探索。固定四个端点的 2,048 种 5×3 布局中，6 步预算内可达 712 次。从零探索成功 544 次，带旧观测成功 681 次。64 步预算下两者都完成 724 个可达任务，带旧观测的路线有 152 条缩短、2 条变长。只比较新任务的移动步数。

[CPU 对照](cpu_generation_memory.md)新增生成停止原因和词元数统计、可选的最大边际相关性重排、分差和分流评估仅统计模式。15,000 个不同分差的合成题拟合累计分配减少 96.09%。在近重复记忆样本中，重排提高了主题覆盖数，也降低了平均查询相似度。

## 2026-12-27 跨任务路线复用、文本停止标记和按词元选记忆

[第 223 章](episodes/episode08_environment_action_loop/chapter223_gridworld_transfer.md)按来源规格验证每条旧轨迹，在同一静态地图上连接不同任务走过的路。对固定三个位置的 512 种 4×3 布局，新任务预算为 5 步。从零探索成功 208 次，仅复用记忆成功 232 次，先查记忆、缺路再探索成功 239 次，覆盖这组实验的全部可达任务。预算不包含采集旧轨迹的成本。

[CPU 对照](cpu_generation_memory.md)记录了 UTF-8 文本标记、按实际分词器限制记忆长度和分组评估的统计模式。16,384 道合成题的完整分组评估累计分配减少 65.24%，七档曲线减少 43.48%。另一个每题 64 类的用例中，分组评估耗时增加 4.03%。

## 2026-12-27 探索记忆复用、流式文本与上下文预算

[第 222 章](episodes/episode08_environment_action_loop/chapter222_gridworld_revisits.md)将完整的成功探索写入记忆，复访时验证动作来源并去除绕路。对固定起终点的 1,024 种 4×3 布局，407 个可达任务全部复访成功，其中 31 个缩短了路线。617 个不可达任务都没有写入。结果来自静态模拟器。

[CPU 对照](cpu_generation_memory.md)新增 UTF-8 流式回调、按渲染字节数选取完整记忆和候选质量仅统计模式。16,384 道合成题的 12 档温度搜索累计分配减少 73.76%，共享主机的计时结果有波动。

## 2026-12-27 局部观测探索、索引刷新和多词元停止

[第 221 章](episodes/episode08_environment_action_loop/chapter221_gridworld_exploration.md)新增 `GridWorldExplorer`。在不使用历史路线和隐藏墙体的条件下，第 40 章的 8 个任务全部成功，44 步通过安全审计。3×3 穷举实验中，6,792 个可达任务全部成功，其中 6,672 个走出最短路线。额外岔路示例展示了紧预算下的失败。

[CPU 对照](cpu_generation_memory.md)记录了 `stop_token_sequences`、`refresh_agent_memory_index` 和 `evaluate_continuation_sets` 的仅统计模式。15,000 道已评分合成题的完整评估分配量从 15,478,016 字节降至 3,667,008 字节，仅统计时为 848 字节。

## 2026-12-27 记忆路线规划、提前停止与决策审核

[第 220 章](episodes/episode08_environment_action_loop/chapter220_gridworld_memory_routes.md)的 `plan_gridworld_memory_route` 只沿同一地图中实际走通过的边找路，逐步标明证据来源。第 42 章中，模型在 `grid/08` 尝试了 16 次向西移动，前 4 次有效。离线规划器从第 12 步后的模拟器状态接手，向北 4 步可到达目标。再晚一步就会报告预算不足。回放没有调用模型或改写记忆库。

[CPU 实验](cpu_generation_memory.md)覆盖普通与缓存生成提前停止、稀疏元数据筛选，以及作答和候选提示审核。旧的生成调用仍会按给定长度输出。

## 2026-12-27 固定题量审核、GPT 生成与批量检索

[第 219 章](episodes/episode10_qwen3_vl_efficient_generation/chapter219_qwen3_shortlist_budget.md)新增 `continuation_shortlist_budget`。沿用 13/40 的先导数据，在展示率下界处，200 题可用约 90.29% 的概率收齐 34 份候选。按 34 份审核时最多允许 0 次遗漏。新题增至 264 道，规划结果变为 46 份、1 次遗漏。

[CPU 对照](cpu_generation_memory.md)覆盖 GPT 最后位置的词表投影、按需预分配 KV 缓存、逐批检索和候选覆盖率曲线。原有训练和完整前向仍输出所有位置的分数。

## 2026-12-27 先导样本与 CPU 工作负载

[第 218 章](episodes/episode10_qwen3_vl_efficient_generation/chapter218_qwen3_shortlist_pilot.md)支持把上一次审核的展示计数传给 `plan_continuation_shortlist_audit`。用 13 / 40 的先导样本估计展示率下界，按一次遗漏规划，264 道新题收齐 46 份候选的概率在下界处约为 90.19%。实际遗漏率仍需独立审核。

[CPU 对照](cpu_generation_memory.md)记录通用生成、候选评估和 GridWorld 检索的分配量。三种通用生成接口均支持 `top_p` 和 `min_p`。持久记忆的向量、文本及上下文查询均支持 `metadata_filter`。

## 2026-12-27 审核候选提示要准备多少道题

[第 217 章](episodes/episode10_qwen3_vl_efficient_generation/chapter217_qwen3_shortlist_planning.md)新增 `plan_continuation_shortlist_audit`。先算在给定遗漏次数下通过审核至少需要多少份候选，再按假设展示率估算总题数。沿用第 216 章的风险限制和展示率示例，按 1 次遗漏规划，至少需要 46 份候选。准备 142 题时收齐概率约为 54.22%，准备 164 题时约为 90.46%。实际能否通过仍由新样本的审核结果决定。

## 2026-12-27 候选提示会漏掉正确答案吗

[第 216 章](episodes/episode10_qwen3_vl_efficient_generation/chapter216_qwen3_shortlist_audit.md)新增 `audit_continuation_shortlists`，单独审核按原规则会展示的候选。审核失败时隐藏提示，保留原有自动作答决定。默认审核的 13 份提示遗漏 1 次，95% 单侧置信上界为 31.63%，超过预设上限 10%。最后 40 题均需人工判断，隐藏的 14 份提示中有 12 份保留了正确答案。五轮中每轮最多只有 19 份提示可供审核，即便全部命中也不足以通过。

## 2026-12-27 拒答后能否帮人缩小选择范围

[第 215 章](episodes/episode10_qwen3_vl_efficient_generation/chapter215_qwen3_continuation_triage.md)新增 `fit_continuation_triage`。固定作答审核规则后，用另一组题中的拒答样本校准候选集合。默认配置下，80 道留出题中自动作答 0 道，27 道给出候选，53 道无提示。展示的候选中 24 份含正确答案，3 份漏掉正确答案。90% 的目标覆盖率适用于筛选展示前的集合。

## 2026-12-27 用独立样本审核作答门槛

[第 214 章](episodes/episode10_qwen3_vl_efficient_generation/chapter214_qwen3_margin_audit.md)新增 `audit_continuation_margin`。先选门槛，再用独立样本估计作答错误率的单侧置信上界。可以把审核结果直接传给单题或批量推理接口。内置的 200 道 MMLU 题按 40、40、120 划分。默认门槛未通过审核，留出集全部拒答，作答错误率未定义。

## 2026-12-27 按候选分差决定是否作答

[第 213 章](episodes/episode10_qwen3_vl_efficient_generation/chapter213_qwen3_continuation_margin.md)用 `fit_continuation_margin` 在校准集上选择作答最多且错误率达标的门槛。可以用完整打分报告或已预填充的提示词直接应用，支持批量推理。固定校准上限 25%，轮换五组 MMLU 校准题，三轮在留出集上全部拒答，两轮有作答，作答错误率分别为 60% 和 62%。这个上限只约束校准样本。

## 2026-12-27 覆盖率与候选数量的取舍

[第 212 章](episodes/episode10_qwen3_vl_efficient_generation/chapter212_qwen3_continuation_curve.md)让同一批候选报告共用多个覆盖率目标。各组的阈值都不变时，复用预测结果并重新统计未达标组数。在 200 道 MMLU 题上，目标覆盖率为 90% 时，平均每题每轮排除 0.48 项，40 道题每轮都保留了正确答案并且排除至少一项。目标为 99% 时，所有题目每轮都保留全部选项。

## 2026-12-27 校准题的选择如何影响预测集合

[第 211 章](episodes/episode10_qwen3_vl_efficient_generation/chapter211_qwen3_continuation_splits.md)新增 `evaluate_continuation_splits`。每组单独校准，其他组用于评估。固定温度 1 和 90% 的目标覆盖率，轮换五组各 40 道 MMLU 校准题，实测覆盖率为 86.875% 至 94.375%。每道题参与四次评估，104 道题每次都保留了全部四个选项。可导出各组统计和每道题的命中次数、最小及最大集合大小。

## 2026-12-27 候选答案的预测集合

[第 210 章](episodes/episode10_qwen3_vl_efficient_generation/chapter210_qwen3_continuation_sets.md)新增 `fit_continuation_set`、`continuation_prediction_set` 和 `evaluate_continuation_sets`。校准、预测与评估复用完整的候选分数。评估记录空集数、单选题数、单选准确率和平均集合大小。冻结 MMLU 评估中，目标覆盖率从 50% 提到 90% 时，保留正确答案的题数从 88 增至 151，平均每题保留的选项数从 1.87 增至 3.66。

## 2026-12-27 在独立题集上检验温度校准

[第 209 章](episodes/episode10_qwen3_vl_efficient_generation/chapter209_qwen3_continuation_calibration.md)提供 `fit_continuation_temperature`。每道题校验并去重一次，再比较各档温度的损失。MMLU 脚本可读取两个独立的逐题结果文件，检查重复 ID 和提示词哈希，也可复现每个学科 5 题校准、20 题评估的离线示例。

## 2026-12-27 候选覆盖率与答题质量

[第 208 章](episodes/episode10_qwen3_vl_efficient_generation/chapter208_qwen3_continuation_quality.md)用 `evaluate_continuations` 分开统计候选是否包含正确答案、模型有机会答对时的准确率，以及所有题目的总体准确率。正确答案缺席用 `nothing` 标注。复算第 37 章保存的 200 道 MMLU 题时，预测和对错标记与原记录逐题一致。

## 2026-12-27 候选答案的相对权重与熵

[第 207 章](episodes/episode10_qwen3_vl_efficient_generation/chapter207_qwen3_continuation_distribution.md)新增 `continuation_distribution`，支持单份或成组完整打分报告。按词元序列去重后分别归一化，首选保留原始下标。改变温度无需再次解码。权重只反映给定候选之间的偏好。

## 2026-12-27 多条提示词共用候选打分与前 K 名筛选

[第 206 章](episodes/episode10_qwen3_vl_efficient_generation/chapter206_qwen3_prompt_batch.md)支持 `score_hf_continuations(prompts, labels)` 和 `top_hf_continuations(prompts, labels; k=2, distinct=true)`。所有提示词先共同检查候选词元和长度，再独立打分。每个分词器只处理一次候选列表。分差决策也复用同一套检查。

## 2026-12-27 筛选前 K 个不同答案

[第 205 章](episodes/episode10_qwen3_vl_efficient_generation/chapter205_qwen3_distinct_top.md)支持 `top_hf_continuations(prompt, answers; k=3, distinct=true)`。重复的词元序列只按首次出现的位置参与排名。分差决策共用同一搜索过程。复用单词元候选集时，筛选只保留最多 2K 个分数和下标对。

## 2026-12-26 跨提示词复用候选与生成约束

[第 204 章](episodes/episode10_qwen3_vl_efficient_generation/chapter204_qwen3_candidate_reuse.md)新增 `prepare_hf_candidates`。同一组答案只需分词和排序一次，可以更换提示词、切换总分或均值、查询前 K 名，也可以比较多个提示词下的首选。首次用于受限生成时构建前缀树，后续请求各自记录生成位置。候选集固定词元 ID，跨模型使用时需确保 ID 含义相同。

## 2026-12-26 候选分差决策与按需静态缓存

[第 203 章](episodes/episode10_qwen3_vl_efficient_generation/chapter203_qwen3_continuation_decisions.md)新增 `decide_hf_continuation`，用前两个不同答案的分差判断是否作答。重复的词元序列只算一次，多个提示词的首选不一致时保留各自的结果并暂不选择。Qwen3 与 GPT-2 文本打分按提示词长度和候选上限分配静态 K/V，`init_static_kv_cache` 和 `XLAKVDecoder` 也支持显式指定 `capacity`。前 K 名筛选只为入选者保留逐词元分数。

## 2026-12-26 精确筛选前 K 个候选与 MoE 提示词复用

[第 202 章](episodes/episode10_qwen3_vl_efficient_generation/chapter202_qwen3_top_continuations.md)新增 `top_hf_continuations`。按对数概率总和或均值选取前 K 个完整答案，保留重复项，并列按输入顺序处理。Qwen3、GPT-2 支持直接传入文本模型，也可复用预填充结果。Qwen3-VL、BF16 和 MoE 卸载使用预填充对象。MoE 只读权重与源会话共享，每个对象独立持有 K/V、专家缓存和读缓冲区，需另计专家缓存预算。

## 2026-12-26 提示词复用与静态缓存有效区

[第 201 章](episodes/episode10_qwen3_vl_efficient_generation/chapter201_qwen3_reusable_scoring.md)增加 `HFScoringPrompt`。Qwen3、GPT-2、Qwen3 BF16 和 Qwen3-VL 可以跨轮复用提示词的 K/V 和首词元分布。每轮支持更换候选和排序方式。单词元候选直接查询分数，多词元候选在本轮内共享前缀。通用文本模型的静态解码只处理有效的 K/V，`XLAKVDecoder` 和 BF16 XLA 的解码与分块预填充在固定形状的计算中将无效部分视为零，防止 NaN 和无穷值污染注意力输出。

## 2026-12-26 候选打分效率与提示词一致性

[第 200 章](episodes/episode10_qwen3_vl_efficient_generation/chapter200_qwen3_scoring_efficiency.md)让缓存文本生成和候选打分只投影提示词末位，同时保留完整 K/V。直接调用 `prefill` 默认仍返回所有位置的分数。Qwen3-VL 支持按候选长度分配静态缓存，Qwen3 MoE 卸载会话能在多条候选间复用专家权重。新增 `continuation_consensus`，可按多次评分的首选和分差决定是否给出答案。Qwen3-0.6B 在同一道题的三种选项排列下分别首选北京、巴黎、巴黎，一致性检查返回 `:disagreement`。

## 2026-12-26 完整候选打分与共享前缀

[第 199 章](episodes/episode10_qwen3_vl_efficient_generation/chapter199_qwen3_continuation_scoring.md)新增 Qwen3、GPT-2、Qwen3-VL 和 Qwen3 BF16 会话的候选打分。一次预填充后，每条不同的非空真前缀只需解码一次。Qwen3-0.6B 在 CPU 上分别用动态、静态缓存给三个完整 JSON 对象打分，首选均为巴黎。与逐个候选完整前向计算相比，逐词元对数概率的最大绝对误差约为 `1.68e-5`。MMLU 单词元选项也已共享一次全词表归一化。

## 2026-12-26 Qwen3 多词元候选

[第 198 章](episodes/episode10_qwen3_vl_efficient_generation/chapter198_qwen3_token_sequences.md)增加 `allowed_token_sequences`，让模型从预先列出的完整词元序列中选择。标签可以共享前缀，生成到任一完整标签时返回 `:sequence`。文本、视觉与部署入口沿用各自的停止规则。151,936 词元的 CPU 采样基准中，top-k 为 40 和 256 时，计算一次分布的耗时均下降约 56%。

## 2026-12-26 Qwen3 词元限制与分数偏置

[第 197 章](episodes/episode10_qwen3_vl_efficient_generation/chapter197_qwen3_token_controls.md)加入 `allowed_token_ids` 和 `logit_bias`。视觉批量聊天可以逐列替换或关闭两项设置。主机端按原始位读取 BF16 分数，避免极小分数在排名时变成零。CPU 全词表 top-p 基准中，预热后的每步分配从 608,208 字节降到 288 字节。

## 2026-12-26 Qwen3 频次与出现惩罚

[第 196 章](episodes/episode10_qwen3_vl_efficient_generation/chapter196_qwen3_penalties.md)增加 `presence_penalty` 和 `frequency_penalty`，支持与重复惩罚叠加。CPU 在每次生成内复用采样缓冲区，改善了第 195 章中先升后降输入的 top-k 耗时。XLA 主机采样还会保留调用方提供的 Float64 随机数精度。

## 2026-12-26 Qwen3 相对概率采样与 CPU top-k 优化

[第 195 章](episodes/episode10_qwen3_vl_efficient_generation/chapter195_qwen3_min_p.md)为文本生成、BF16 会话、XLA 主机采样和 Qwen3-VL 加入 `min_p`。批量采样可以单独调整或关闭某列的阈值。CPU 小 k 筛选复用概率缓冲区，同分时仍优先保留词表中靠前的词元。

## 2026-12-26 Qwen3 逐词元对数概率

[第 194 章](episodes/episode10_qwen3_vl_efficient_generation/chapter194_qwen3_logprobs.md)为普通文本生成、BF16 会话、XLA 主机采样和 Qwen3-VL 生成增加 `top_logprobs`。传入 0 只记录选中词元的原始对数概率，正整数指定保留的候选数。批量请求可逐列设置，默认关闭。候选排序与语义检索共用同一个实现，临时索引数最多为候选数的两倍。

## 2026-12-26 Qwen3 重复惩罚

[第 193 章](episodes/episode10_qwen3_vl_efficient_generation/chapter193_qwen3_repetition.md)为普通文本生成、BF16 会话、XLA 主机采样和 Qwen3-VL 生成加入重复惩罚。调用方可指定历史窗口和是否计入提示词。每个批量会话独立记录真实词元，忽略批量对齐和 XLA 分块填充。默认系数 1 保留原有输出。

## 2026-12-26 Qwen3 停止词

[第 192 章](episodes/episode10_qwen3_vl_efficient_generation/chapter192_qwen3_stop_strings.md)为文本生成、BF16 和 XLA 会话、Qwen3-VL 聊天增加 `stop_strings`。当停止词跨越多个词元或落在词元内部时，`on_text` 和 `completion` 只保留停止词之前的回答，原始 ID 和采样记录保留到命中词元。批量聊天可以按列覆盖共享设置，HTTP 生成接口可传入 `options.stop` 数组。

## 2026-12-26 Qwen3 流式文本

[第 191 章](episodes/episode10_qwen3_vl_efficient_generation/chapter191_qwen3_text_stream.md)为 `generate_hf_text`、Qwen3 BF16 和 XLA 会话、Qwen3-VL 聊天增加 `on_text`。批量聊天逐列保留未完成的 UTF-8 字符。终端和 XLA HTTP 服务也能及时输出已完整的前缀，遇到非法字节后继续发送后面的文字。

## 2026-12-26 Qwen3-VL 混合批量生成与逐词元回调

[第 190 章](episodes/episode10_qwen3_vl_efficient_generation/chapter190_qwen3_vl_mixed_batch.md)支持在一次图像或视频批量生成中混用贪心与采样，按会话覆盖温度、top-k 和 top-p。单条及批量接口均可同步接收词元。批量回调返回 `:stop` 后，当前列结束，其他列继续使用原来的随机数位置。运行中的批次仍保持固定列数。

真实 Qwen3-VL-2B-Instruct 在 CPU Float32 下完成双会话对照。第一条贪心会话在首个词元后结束，第二条的 16 步采样记录与基线逐项相等。CUDA 路径尚未实测。

## 2026-12-26 预训练 Stable Diffusion 1.5 与 LoRA

[第 186–189 章](episodes/episode17_pretrained_sd/README.md)使用原 RunwayML SD 1.5 权重的固定公开镜像。Julia 校验 15 个文件、读取单张量、处理图文数据并管理模型会话。可选的本地 PyTorch、Diffusers 与 PEFT 后端支持 CPU 和 CUDA。CPU 实测已完成 512×512 文生图、四对照片与英文描述的 LoRA 训练和适配器重载。相同种子下的[两张输出](episodes/episode17_pretrained_sd/comparison.png)平均像素绝对差为 0.02477。第 186–189 章在 CPU 上通过 112 项离线测试、13 项真实权重检查和 15 项可选的跨进程后端检查。显卡性能和泛化效果尚未验证。

## 2026-12-26 Stable Diffusion 与真实图文训练

[第 182–185 章](episodes/episode16_stable_diffusion/README.md)支持从真实照片与中文描述训练卷积 VAE、CLIP 和文本条件 U-Net。训练器可分批校准潜变量，也可复用已有参数单独微调去噪器。四章 CPU 测试 308/308 通过。用四张照片从头训练后，在新进程中只加载推理模型，使用同一组提示词和种子，生成的 PNG 与训练进程输出逐字节一致。四对图文的小样本拟合仅用于验证流程，开放词汇泛化和 GPU 性能仍待验证。这一卷从头训练的小模型使用 LifeAI 自身的权重格式。

## 2026-12-26 文本条件扩散与文生图

[第 178–181 章](episodes/episode15_text_to_image/README.md)实现多头交叉注意力、CLIP 双塔和 TextDiT，接入字节分词、图文对比训练、正负提示词引导、DDIM 和 DDPM。CPU 示例从合成图文对训练并生成四种中文描述的彩色条纹。潜空间路径用 VAE 解码对照验证。真实图像训练、开放词汇生成和 GPU 性能尚未评估。

## 2026-12-26 扩散去噪模型与采样

[第 174–177 章](episodes/episode14_diffusion_models/README.md)实现 U-Net、DiT、DDPM 训练与采样、确定性 DDIM 跳步采样和无分类器引导。CPU 示例分别在合成灰度图像和标准化的 VAE 后验均值上训练去噪器。集成测试覆盖随机数回放、逐样本时间步、图块还原、类别引导与潜变量解码。真实图片的生成质量和 GPU 性能尚未评估。

## 2026-12-26 连续与离散潜变量

[第 172–173 章](episodes/episode13_latent_models/README.md)实现全连接和卷积自编码器、可重放的高斯后验采样，以及带直通梯度的向量量化。CPU 训练示例验证了三种模型的留出集重建误差均随训练降低，并用已知噪声检查 VAE 潜变量和扩散接口的兼容性。离散生成先验仍待训练。

## 2026-12-26 可训练的 Vision Transformer

[第 171 章](episodes/episode12_vision_transformers/chapter171_vision_transformer.md)复用双向 TransformerBlock，实现 Lux 图像分类器和视觉编码器。CPU 测试独立核对分块顺序、逐头注意力和梯度。合成条纹分类训练 30 步后，32 张留出图片全部分类正确。真实图像性能仍需评估。

## 2026-12-26 视觉特征复用、流式跟踪与检索阈值

[第 169 章](episodes/episode10_qwen3_vl_efficient_generation/chapter169_qwen3_vl_prepared_media.md)允许在单条或批量聊天中复用同一视觉塔的图像和视频特征。复用时保留原时间戳，新增媒体合并做一次视觉前向。每条会话的停止词元可以分别继承、替换或清空。验证范围为 CPU 小模型与合成输入。

[第 170 章](episodes/episode10_qwen3_vl_efficient_generation/chapter170_qwen3_vl_real_tracking.md)在 Julia 中逐帧接收检测框，将首帧校准和尺度平滑用于单目标跟踪。逐帧对照覆盖第 167 章已有的两段实拍视频、两档输入尺寸和两种精度，首帧只用于初始化。未新增实拍样本。

[语义记忆和持久记忆](cpu_generation_memory.md)可按最低相似度过滤查询结果。无匹配时，检索上下文返回 `nothing`，智能体可以继续使用原始提示词。

## 2026-12-25 视频预处理与批量检索

[第 168 章](episodes/episode10_qwen3_vl_efficient_generation/chapter168_qwen3_vl_video_preprocessing.md)在 CPU 上将已采样的 128 帧 96×128 视频直接写入视觉输入矩阵，累计分配减少 84.6%。批量生成可按会话设置长度上限。[语义记忆检索](cpu_generation_memory.md)在多个查询间复用排序索引。[实拍框离线重放](qwen3_vl_real_video_replay.md)增加固定宽高、固定宽高比和尺度平滑对照。

## 2026-12-22 遮挡后的身份恢复与实拍逐帧定位

[第 166 章](episodes/episode10_qwen3_vl_efficient_generation/chapter166_qwen3_vl_occlusion.md)使用实际观测间隔预测位置，遮挡时留空。合成实验中，固定尺度面积过滤移除 13 个整幅误检框。三组短遮挡中 6 次目标重现均恢复原身份，六帧连续缺失时拒绝输出轨迹。

[第 167 章](episodes/episode10_qwen3_vl_efficient_generation/chapter167_qwen3_vl_real_video.md)覆盖两段实拍视频共 64 帧。BF16 输入放大两倍后，交并比至少 0.5 的帧数从 7 增到 41，中心偏差至多 20 像素的帧数从 54 降到 49。首帧标注校准另行比较后 31 帧。David 上有改善，FaceOcc2 上未超过固定沿用首帧框的平均交并比。尚未验证实拍双目标的遮挡恢复。

## 2026-12-22 双图分叉分析与双目标跟踪

[第 164 章](episodes/episode10_qwen3_vl_efficient_generation/chapter164_qwen3_vl_precision.md)在双图第 38 步发现，最终 BF16 舍入前两个后端的候选次序已经不同。更换为相同的输出层输入后，128 次首选全部相同。独立 Float32 参考在该步也选出 4707，因此保留正常选词规则。单条与批量接口新增可选的 `allow_fp32_vision=true`，用于加载了 Float32 视觉权重与 BF16 文本权重的情况。

[第 165 章](episodes/episode10_qwen3_vl_efficient_generation/chapter165_qwen3_vl_multi_motion.md)增加严格多框解析、镜像复核和双目标关联。快慢运动、静止与相向运动四段合成视频的 256 个框，平均中心误差为 3.75 像素。没有身份互换，折返最大时间偏差为 0.5 秒。仅验证了目标始终可见且不重叠的情形。

## 2026-12-22 长序列对照与视频运动理解

[第 161 章](episodes/episode10_qwen3_vl_efficient_generation/chapter161_qwen3_vl_bf16_long.md)的双图和视频输入各生成 128 步。Julia 动态缓存和复用静态缓存的 logits 与 K/V 逐位一致。独立 BF16 参考中，双图在第 38 步首次分叉，视频的 128 个输出 token 全部一致。

[第 162 章](episodes/episode10_qwen3_vl_efficient_generation/chapter162_qwen3_vl_frame_pairs.md)的相邻帧采样在 16 次合成计数请求中全部答对，均匀抽帧为 8 次。该选项不改变默认抽帧方式。模型直接描述运动时仍然遗漏折返。[第 163 章](episodes/episode10_qwen3_vl_efficient_generation/chapter163_qwen3_vl_motion.md)通过逐帧定位和位移阈值确认 23 次折返，最大时间误差为 0.5 秒。仅覆盖四段合成单目标视频。

## 2026-12-22 Qwen3-VL 批量缓存复用与采样

[Chapter 159](episodes/episode10_qwen3_vl_efficient_generation/chapter159_qwen3_vl_batch_static.md) 在同一套 56 块 K/V 存储上切换三、二、一、三条请求。每种精度内，动态、新建静态和显式复用的逐步 logits、K/V 前缀及生成结果逐位一致。三条各生成 32 枚 token 时，复用缓存使累计 GPU 分配在 Float32 下减少 11.34%，在 BF16 下减少 10.54%。

[Chapter 160](episodes/episode10_qwen3_vl_efficient_generation/chapter160_qwen3_vl_batch_sampling.md) 增加批量 temperature、top-k、top-p、固定抽样矩阵及分布记录。独立的 Transformers BF16 逐条贪心输出与 Julia 批量输出在三条短请求中一致，共 24 枚 token。同前缀 logits 的最大绝对差为 0.75。合成视频里只有一个运动方块，16 帧和 32 帧时模型误答两个。64 帧和 128 帧时数量正确，仍未说明折返运动。详见第 160 章的单条与合批对照。

## 2026-12-22 Qwen3-VL 长视频与不等长批量生成

[Chapter 157](episodes/episode10_qwen3_vl_efficient_generation/chapter157_qwen3_vl_long_video.md) 覆盖 128 帧视频和双图 128-token 生成。修复 BF16 长序列 softmax 的求和顺序后，动态缓存与显式复用缓存的逐步 logits 和有效 K/V 分别在 Float32、BF16 下逐位一致。

[Chapter 158](episodes/episode10_qwen3_vl_efficient_generation/chapter158_qwen3_vl_batch.md) 支持图像、视频、混合请求同时预填充与增量解码。三条输入长度为 86、52、126，提前结束测试输出长度为 1、8、8。Float32 全词表 logits 对独立 Transformers 的最大绝对误差为 5.436e-5。BF16 批量与单条生成选出相同的 24 枚 token，logits 仍有差异。

## 2026-12-12 Flint 1.1 单查询分块注意力

DSW 上的 24 对解码计时全部缩短。128、1K、4K、8K 输入时中位吞吐分别达到 118.20、118.33、113.02、104.78 token/s。132 个完整词表向量逐位一致，7 组贪心生成相同。8K 预填充占总耗时的大部分，整次请求耗时缩短约 4.7%。[方法与复现](flint_dsw.md#parallel-split-k-for-one-query) · [逐次计时](../benchmark_results/flint_1_1_decode/attention.json)

## 2026-12-12 Flint 1.1 图重放与长生成

在 1,200 MiB Julia 堆提示下，图重放仅在 24 对短请求中的 4 对解码更快，默认仍用常规执行。34 token 中文提示的固定长度贪心生成中，256 和 1,024 token 的请求总耗时中位数分别缩短 3.0% 和 3.1%。两种模式在流式与非流式 HTTP 中输出相同的 1,122 字节。四档短请求共核对 132 个完整词表向量和 7 组贪心生成。[计时和跟踪来源](flint_dsw.md#cuda-graph-comparison-at-the-standard-heap-setting) · [逐轮生成数据](../benchmark_results/flint_1_1_decode/generation.json)

## 2026-12-12 x86 CPU 上的 BF16 量化与导入

DSW 复现了 Julia 1.12.6 / LLVM 18 在默认优化级别下生成 BF16 向量指令失败的问题。修复覆盖量化、反量化、safetensors 导入和 Qwen3 的 RoPE 表。两种 CPU 特性配置各有 1,507,328 个位模式与标量结果一致。原生 `-O2` 专项通过 381 项，独立检查通过 10 项。[复现、实现范围与 CI 配置](cpu_bf16.md)

## 2026-12-12 Flint 1.1 单份 NVFP4 权重加载

DSW 的原生加载器可直接读取 ModelOpt 权重。使用 `--portable-device reconstruct`，同配置进程在推理前的常驻显存从 43,414 MiB 降至 22,192 MiB，减少 48.9%。导出时逐个恢复投影，36,440 个投影和 294 个浮点张量与源文件一致。132 个完整词表向量和 7 组贪心生成均一致。流式和非流式 HTTP 各生成 256 个 token，文本逐字节相同。[使用方法](flint_dsw.md#single-copy-native-nvfp4-import) · [全量校验](../benchmark_results/flint_1_1_decode/compact.json)

## 2026-12-12 Flint 1.1 显卡路由

在同一份分组权重上用 `--routing device` 切换单 token 路由。DSW 实测每步从 GPU 回传 1 次、1,128 字节，原路径为 47 次、48,128 字节。四档解码中位吞吐为 83.64–101.06 token/s。24 对中 23 对解码更快，8K 有一对明显变慢，端到端中位耗时仅下降 2.5%。132 个完整词表向量逐位一致，7 组贪心生成相同。保留主机路由为默认设置。[使用与复现](flint_dsw.md#device-routing-for-sm120-decode) · [全部记录](../benchmark_results/flint_1_1_decode/device-routing.json)

## 2026-12-12 Flint 1.1 SM120 分组专家解码

Blackwell 上每层的 14 个门控和上投影合并为一次启动，7 个下投影合并为另一次。单步内核启动从 1,934 次降至 1,041 次。24 组交替对照的解码耗时均缩短，四档解码吞吐中位数提高 44.7%–56.9%。8K 预填充波动较大，总耗时中位数仅缩短 0.5%。132 个完整词表向量逐位一致，7 组贪心输出相同。[实现与复现](flint_dsw.md#grouped-sm120-expert-decode) · [逐次记录](../benchmark_results/flint_1_1_decode/grouped.json)

## 2026-12-12 Flint 1.1 路由和专家合并缓冲区

47 个稀疏层在一次前向中复用 cuBLAS 系数、路由分数和专家输出。DSW Blackwell 单步内存池分配从 208 次降至 23 次，主机到 GPU 的复制从 94 次降到 1 次。GPU 到主机的复制仍有 47 次。四档解码吞吐中位数变化为 −0.16% 至 +1.98%，132 个完整词表向量逐位一致，7 组贪心输出相同。[实现和边界](flint_dsw.md#single-token-router-and-expert-merge-buffers) · [逐次报告](../benchmark_results/flint_1_1_decode/gate.json)

## 2026-12-12 Flint 1.1 单 token 嵌入与残差归一化

DSW 的原生 NVFP4 路径直接读取单个 token 的嵌入，在 2048 维隐藏状态上合并残差加法和 BF16 权重归一化。两步优化合计将解码单步内存池分配从 795 次降至 208 次，内核启动从 2,036 次降至 1,934 次。1K 输入三种模式各跑 12 轮，合并版在 10 轮中比初始路径更快，总耗时中位数下降 3.3%。128 token 的第二阶段单独解码耗时上升 3.4%。两阶段各有 132 个完整词表向量逐位一致，7 组贪心输出相同。[实现与性能边界](flint_dsw.md#single-token-embedding-and-residual-normalization) · [三组对照](../benchmark_results/flint_1_1_decode/residual.json)

## 2026-12-12 Flint 1.1 单 token 注意力工作区

原生 NVFP4 前向在 49 层间复用投影与分块注意力的临时存储。单步内存池分配从 795 次降至 408 次，内核启动仍为 2,036 次。四档输入的解码速度有升有降，1K 输入六组对照的总耗时中位数上升 24.7%。132 个完整词表向量和 7 组贪心生成保持一致。[工作区和测试](flint_dsw.md#single-token-attention-workspace) · [计时与追踪](../benchmark_results/flint_1_1_decode/workspace.json)

## 2026-12-12 Flint 1.1 查询和键的归一化与旋转位置编码

第二轮对照在两侧都启用了单 token 的 BF16 权重归一化。合并查询和键的缩放与旋转写回，并跨窗口复用位置表后，4K 和 8K 输入的预填充中位耗时分别降低 18.2% 和 19.8%，预填充加 32 步解码的总耗时分别降低 12.5% 和 25.1%。128 和 1K 输入的总耗时分别增加 0.04% 和 0.5%。132 个完整词表向量逐位一致，7 组贪心输出相同。[同卡对照](flint_dsw.md#fused-query-and-key-normalization-with-rope) · [逐次数据](../benchmark_results/flint_1_1_decode/head_norm.json)

## 2026-12-12 Flint 1.1 BF16 权重归一化

DSW 上的同进程交替对照覆盖 128、1,024、4,096、8,192 token。单 token 解码的 197 次归一化匹配 CUDA.jl 的归约顺序，单步内存池分配从 1,358 次降到 865 次。24 组中 22 组解码更快，四档吞吐中位数提高 6.1%–13.7%。1K 预填充中位耗时增加 2.0%，预填充加 32 步解码仍缩短 4.6%。132 个完整词表向量逐位一致，7 组贪心输出相同。[实现及测量](flint_dsw.md#bf16-weight-rmsnorm-during-flint-11-decode) · [逐次数据](../benchmark_results/flint_1_1_decode/rmsnorm.json)

## 2026-12-12 Flint 1.1 专家路由

在两侧均使用打包预填充的对照中，改进小规模 top-k 选择后，4K 和 8K 预填充中位耗时分别从 2.701 和 6.686 秒降至 1.548 和 4.197 秒。132 个完整词表向量与上轮及本轮基线逐位一致，7 组贪心生成相同。1K 输入的三轮总耗时中位数增加了 24.9%，随后十组交替复测均缩短，中位数下降 6.1%。[路由实现及验证](flint_dsw.md#flint-11-stable-top-k-routing) · [四档对照](../benchmark_results/flint_1_1_prefill/router.json) · [1K 复测](../benchmark_results/flint_1_1_prefill/router-1024.json)

## 2026-12-12 Flint 1.1 多 token 预填充

在单 token 解码优化基础上，原生 NVFP4 稀疏层按 token 共享量化结果，在同一 CUDA 流复用专家临时缓冲区。DSW Blackwell 同进程交替对照中，128 至 8,192 token 的预填充中位耗时降低 51.6%–81.9%。8K 输入加 32 步解码的总耗时从 13.424 秒降至 6.612 秒，单独解码中位耗时增加 4.3%。132 个完整词表向量逐位相同，7 组贪心生成一致。[实测与复现](flint_dsw.md#flint-11-routed-expert-prefill) · [原始计时与单层追踪统计](../benchmark_results/flint_1_1_prefill/summary.json)

## 2026-12-12 Flint 1.1 单 token 解码

Flint 1.1 原生 NVFP4 路径复用专家投影缓冲区，并在每个稀疏层合并激活和量化。DSW Blackwell 上，单步内存池分配从 3,003 次降至 1,358 次，CUDA 内核启动从 3,868 次降至 2,599 次。四档输入的解码吞吐中位数提高 33.2%–78.5%，132 个完整词表向量逐位一致，7 组贪心生成的 token 序列相同。8,192 token 输入的预填充耗时更长，加上 32 步解码后的总耗时中位数上升 2.9%。[同卡对照与复现](flint_dsw.md#flint-11-single-token-expert-decode) · [逐次数据](../benchmark_results/flint_1_1_decode/summary.json)

## 2026-12-03 Flint 1.1

Flint 1.1 支持官方 NVFP4 权重和结构化工具调用。DSW 同卡复测中，合并三项优化后，128 到 8,192 token 的预填充加 32 步解码耗时降低 8.1%–14.2%。8K 单独解码吞吐下降 1.3%，132 个完整词表 logits 向量与优化前逐位相同。 [Flint 对测和逐步追踪](flint_dsw.md)

## 2026-12-01 具身闭环验收

[Episode 11](episodes/episode11_embodied_multimodal_agent/README.md) 已完成 MuJoCo 固定布局双任务验收。Qwen3-VL-2B-Instruct BF16 在 DSW Blackwell 上根据相机图像定位，末端到达 9/9，其中六个为固定留出布局。三种推物布局均在两步内成功。无接触对照的圆盘保持原位，联锁对照在第一次动作后冻结，两者均写入零条记忆。[Chapter 156 测试与报告](episodes/episode11_embodied_multimodal_agent/chapter156_mujoco_contact_push.md)

## 2026-11-25 活动工作

- **Episode 08 已 Closed（[`Chapter 150 — Adapter-Agnostic 动作安全契约`](episodes/episode08_environment_action_loop/chapter150_adapter_action_safety.md)）**：新增不绑定 GridWorld 的 `SafeEnvironmentAdapter`、`ActionSafetyPolicy`、`SafeActionRequest`、`SafeActionOutcome`、`EmergencyStopState`、离线审计校验 `verify_safe_adapter_audit` 与安全工具包装 `safe_environment_tool_registry` / `safe_gridworld_tool_registry`，完整覆盖动作超时、执行失败确定性分类（`:not_executed` vs `:uncertain`）、连续失败熔断、手动/外部联锁 e-stop 锁存与复位以及有界幂等执行；Episode 08 回归 `379/379` 通过，关闭 Episode 08 最后一项未结条件。
- **Episode 10 推进至 [`Chapter 152 — Qwen3-VL 视频容器解码、采样生成与图文混合 Static Cache 复用`](episodes/episode10_qwen3_vl_efficient_generation/chapter152_qwen3_vl_video_container.md)（Closed）**：在 Chapter 151（[`summary.json`](../benchmark_results/qwen3_vl_video/summary.json)，SHA-256 `ee2a24d2a82e74b8f461100b620811fae76b877a07c6a5d7b08b272acd8be9fe`）基础上，新增 `src/data/hf_qwen3_vl_video_io.jl`（自动解析 `ffmpeg`/`ffprobe` 或 `FFMPEG_jll`，官方均匀帧采样与字节预算 fail-closed），并让 `qwen3_vl_process_video` / `generate_hf_qwen3_vl` 直接消费 `.mp4` 等容器路径；DSW `NVIDIA RTX PRO 5000 72GB Blackwell` 上真实 `Qwen3-VL-2B-Instruct` 在 Float32 与 BFloat16 下各复用单块 `capacity=256` 静态缓存跨单图 / 8 帧 MP4 greedy / 8 帧 MP4 可重放采样 / 图文混合 / 16 帧 MP4 五轮请求，全部 56 块 K/V 设备指针保持不变且与 fresh `:dynamic` 逐步 logits 逐位一致（报告 [`benchmark_results/qwen3_vl_video_container/summary.json`](../benchmark_results/qwen3_vl_video_container/summary.json)，SHA-256 `db6e3e609556b601704dce5e439e70acb51853655341d38df92f501cc97d1c64`）。Episode 10 仍保持 Open（超长视频显存压测、batch/padding 与整图编译未关闭）。
- **新开 Episode 11 并闭合 [`Chapter 153 — 具身多模态 VLA 安全闭环`](episodes/episode11_embodied_multimodal_agent/chapter153_embodied_vla_loop.md)（Closed）**：新增 `src/agent/embodied_vla.jl`，建立 `VisualAgentObservation`、连续 2D 平面机器人环境 `Kinematic2DEnvironment`（非 GridWorld 绑定）与双环境 RGB 渲染、`safe_kinematic2d_tool_registry`（复用 Chapter 150 `SafeEnvironmentAdapter`）、`run_embodied_vla_episode`（`:image`/`:video`、确定性幂等键、急停立即阻断与 clean-success-only 记忆写回）、`qwen3_vl_embodied_policy` 与离线完整性校验 `verify_embodied_vla_trace`；离线 CPU 专项 `39/39` 通过；真实 `Qwen3-VL-2B-Instruct` BF16 在 Blackwell GPU 上完成视觉描述、实时 `:video` 相机输入生成合法 `drive` `<tool_call>` 并经由安全适配器执行与解析/幂等拦截的端到端审计 smoke（报告 [`benchmark_results/embodied_vla/summary.json`](../benchmark_results/embodied_vla/summary.json)，SHA-256 `d4fe1bb249f202febe6c99af0da452b3ea7a5b3728036c0d4ad44fd8f2e74cfc`）。Episode 11 保持 Open（尚未接入 MuJoCo/Isaac 外部物理仿真进程或真机控制总线）。
- **Ripple-65B / Console Router / Blackwell NVFP4 微基准**：恢复 DSW Julia 1.12.6 + CUDA 12.9 + Lumen 0.1.0 环境；新增 Ripple Blackwell 原生 cuBLASLt NVFP4 GEMM（`prepare_ripple_nvfp4`、`ripple_native_fp4_stats`、共享输入多投影及 `--nvfp4-backend`）、TP8 实时 TCP SSE 流式与增量游标、`parse_ripple_tool_calls`，并升级 `tools/console/server.py` 端到端转发流式 delta 与结构化 `tools`/`tool_calls`（无工具支持 worker 自动 fail-closed）。Ripple-65B 精确投影几何 Blackwell 微基准（合成权重，报告 [`benchmark_results/ripple_nvfp4_blackwell/summary.json`](../benchmark_results/ripple_nvfp4_blackwell/summary.json)，SHA-256 `83926ee158e9d6f3e045b911ec5015d532d21653ce37f43dc00ef8302e2634f8`）实证 `:token` 激活缩放在 decode（`1.82×–2.60×` vs BF16）与 prefill（`2.04×–3.54×` vs BF16、`107×–191×` vs INT4）全面胜出，cosine `0.9909–0.9911`。Ripple Julia `281/281`、console Python `65/65`（本地与 DSW 双端）、Lumen Rust `51/51` 全部通过；全仓默认 `test/runtests.jl` 在 DSW 上 **`37,076` 项通过、0 失败、0 错误**（另有 2 项 opt-in broken 跳过）。完整 65B NVFP4 权重导出与远程 8 卡 DLC 重部署留作后续阶段。

## 2026-10-26 活动工作

[`Chapter 149 — Qwen3-VL 多图生成与上下文预算`](episodes/episode10_qwen3_vl_efficient_generation/chapter149_qwen3_vl_multi_image.md) 已于 2026-10-26 Closed。同/跨 user 消息多图接通 raw processor、vision、mRoPE 与 greedy/sample，保留单图字段并新增逐图尺寸。修复视觉 token 重复预算、极小合法 temperature 溢出，以及真实多图触发的 BF16 context GEMM 步长差异：仅调整 weight_perm 有效形状并刷新 kernel 参数，保留物理缓冲。双图 Transformers oracle 两进程逐字节一致；沙箱外 RTX 4090 D 上 Float32/BFloat16 的 24 个 8-token raw/token、dynamic/static/reuse 请求全部通过，逐步 logits、分布及有效 K/V 同 dtype exact，Float32 HF 最大误差 `5.8174e-5`。初版默认集成 `17,557` 项通过、2 项跳过；步长修复后 Episode 09/10 `5,665` 项通过、1 项跳过，专项 GPU `98/98`。见[最终报告](../benchmark_results/qwen3_vl_multi_image/summary.json)，SHA256 `6afd957cf9b5683fede47d610505773e7910270494a8a38f7dffb13c489d0754`。本轮未重跑旧 256-token 性能与分叉时间线；长多图生成、video、padding 和整图编译仍未关闭，Episode 10 保持 Open。

## 2026-10-15 活动工作

[`Chapter 148 — Qwen3-VL 可重放采样生成`](episodes/episode10_qwen3_vl_efficient_generation/chapter148_qwen3_vl_sampling.md) 已于 2026-10-15 Closed。token 与 raw 图文入口新增显式 `strategy=:sample`，支持 temperature、top-k、top-p、RNG、固定 uniform 和可选分布 trace；默认 greedy 不变。配置与全部 uniform 在 cache reset 和 vision 前验证，沿用 Chapter 147 显式 cache 复用。CPU 专项 `1345/1345` 通过，包括独立采样 oracle、Float32/BF16 dynamic/static/reuse、Float64 CDF 边界与失败原子性。真实 RTX PRO 5000 72GB BF16 的 32/128/256-token fresh/reused 请求已全部通过，逐步 logits、分布与有效 K/V exact，独立采样 oracle 和 top-k=1/greedy 对照也通过。[GPU 报告](../benchmark_results/qwen3_vl_sampling/summary.json) SHA256 为 `e8243043be75ccea7bd4ce351b98d19790b7a7ff44d54bbd0fe77b64b99bbaca`。同时修复 `top_p=1` 时 Float32 累积提前到 1 而误删尾部候选的问题。DSW 默认集成 suite `16,825` 项通过，另有 2 项 opt-in 跳过；Chapter 148 关闭。

同轮新增 RTX PRO 5000 72GB 的 Qwen3-8B 原生 `40960` context profile，并将 HTTP 输出 cap 与默认输出分离：默认 `512`，可设置 cap `40896`，请求仍受 `64` token prefill bucket 与总 context 联合预算约束。现已在 DSW 原 loopback `11435` 端口 ready，`load_count=1`，HTTP `6/6` 成功。`40896+64` 整窗 prefill/decode 为 `55.9126 / 7.7723` 秒，`64+2048` 长输出 decode 为 `99.2522` 秒（`20.6242` tok/s）；最大输出预算准入与超一拒绝、中文 streaming 及两个 CLI 客户端通过。这里只实跑到 2048 输出，不能称已经生成 40K 输出。服务进程显存为 `34,833,694,720` bytes（约 `32.44 GiB`）；全机采样峰值 `41,372,614,656` bytes 包含并行 VL 验证。见[完整报告](../benchmark_results/qwen3_8b_pro5000_40k/summary.json)，SHA256 `d2d32c47deb1301f073d0a7fcec2566d7e570c7a3a20fcee27da8b60256efbbb`。

## 2026-10-13 正确性更新

[`Chapter 145 — Qwen3-VL 静态 decode 的完整参数绑定`](episodes/episode10_qwen3_vl_efficient_generation/chapter145_qwen3_vl_parameter_binding.md) 已关闭。共享 embedding、替换其余参数并 reset/re-prefill 时，旧 Ready 曾继续读取旧权重；CPU BF16 全零 final_norm 复现得到错误非零 logits。现已按 embedding、blocks、final_norm 和 spec 完整核对来源，绑定变化时重建派生状态，CUDA workspace 复用也采用同一条件。新增 300 项 CPU BF16 回归与 456 项 RTX 4090 D CUDA 回归通过；同参数 Ready/scratch identity 保留。真实 2B 的 32/128/256-token 剖面保持稳态 CPU/GPU 零分配，首次 decode 为 10,816 CPU bytes；长生成仍在原来的 step 70 分叉。随后 Chapter 146 已在 GPU 复现并修复两个存活 cache 共享工作区的问题，26 项生命周期回归通过；真实 2B 全部 token 与逐步 logits 哈希不变，新 cache 首次 decode 分配独立父缓冲，后续仍零分配。Chapter 147 已完成显式复用同一 static cache 的高层生成接口：421 项 CPU 回归和真实 2B GPU 图像/文本/图像往返验证通过，完整准备失败时保留旧请求。Episode 10 保持 Open。

## 当前活动阶段

[`Chapter 47 — Qwen3-VL 长生成 allocation profile 与 decoder workspace 归因`](episodes/episode10_qwen3_vl_efficient_generation/chapter47_qwen3_vl_long_generation_profile.md) 已于 2026-08-22 Open。它没有先猜测应该复用哪块临时数组，而是为 bounded-static 单 token decode 增加 internal stage runner：request 层的 token embedding/mRoPE/final norm/vocabulary logits，以及每层的 norm、Q/K/V projection、QK-Norm、RoPE、K/V write、attention、O projection/residual 和 MLP 均可由诊断调用方独立包裹。默认 tiny 回归证明 profiled/unprofiled logits、四层 K/V、position 与 `rope_delta` exact，固定 48-stage 顺序完整。2026-10-08 在持久 Transformers 4.57.0 / PyTorch 2.7.1+cpu oracle 上，两个独立进程导出了逐字节相同的 256-token Float32/CPU timeline，外层 SHA256 为 `72461330a8c5a0e74e7489abfdd481223aeb47d6c161fdc12dc0048e82690140`，前四枚仍是 `[1987, 2169, 375, 265]`。同一天 RTX 4090 D 的 BF16 static benchmark 在 256-token warmup 的 generated step 79 fail closed：前 78 枚 exact，LifeAI zero-based token `281`（` p`），HF Float32 top-1 为 `2518`（` red`），runner-up 是 `281`，margin `0.04928589`。blocker JSON SHA256 为 `90b10f6cb25489984314bfb02b727557fd25d71a1a1424c08bda98301d00c8d4`，`closed=false`。随后在同一条正确前缀上把 LifeAI Float32 CUDA 与 BF16 CUDA 拆开：两者 cache position 都是 `154`、`rope_delta = -56`、mRoPE coordinate 都是 `97`。Float32 79/79 argmax 与 HF 相同，step 79 logit 为 `25.939201 / 25.889925`；BF16 前 78 步相同，step 79 落成 `26 / 25.875` 并选中 HF runner-up `281`。诊断 JSON SHA256 为 `ebd90347601b12abfbca79d656c7c8f39d859ea0858575db97624cfbcbdf0fbb`，`classification="cross_dtype_boundary"`。把 HF token 逐枚喂回去后，Float32 CUDA 256/256 argmax 仍一致，最终 position `331`；BF16 只有 step 79 和 step 95 离开，step 95 的两个 logit 都是 `28.375`。teacher-forced JSON SHA256 为 `126bb11234031f20b7dcc1475c515c76ca76e2819b71d5ab58cab8495c6edf07`。随后用显式 `LIFEAI_QWEN3_VL_PROFILE_RECORD_DIVERGENCE=true` 和一次 repeat 读取了 BF16 allocation：position `107 / 203 / 331` 的最后一步 profiled/unprofiled CUDA.jl bytes 与 allocation count 逐项相等，`kv_write` 为 0，dominant stage 都是 `attention`，bytes 为 `465,920 + 123,648 × position`。报告 SHA256 为 `b317f7fd4191f6f04a7f7023b3fda59fc59458174cb3a6f4dbde443038112a6f`，`closed=false`。随后把单 token BF16 decode 的 K/V permute 与 score/softmax 收进 capacity 上界、28 层共用的 scratch。重测报告 SHA256 为 `66c9afd64bc81a10c89c11f76313b5f99061a254e4b325f7e76378a26924a4a7`。position `107 / 203 / 331` 的 attention 都降到 `7,168` bytes，整步合计都是 `10,563,721` bytes，`kv_write` 仍为 0。最大头变为不随 position 增长的 `mlp_activation`（`2,752,512` bytes）。三次 repeat 的关闭采样 SHA256 为 `1a915560007e1424fedc77a0297ea66e910baa72de8aef9f1b23b6607f7954b2`：32-token prefix 与 HF 相同，128/256 在 step 70 分叉且三次 timeline 各自 deterministic。Chapter 47 于 2026-10-08 Closed。[`Chapter 48`](episodes/episode10_qwen3_vl_efficient_generation/chapter48_qwen3_vl_mlp_activation.md) 核对了融合 `mlp_activation`：每层 5 个 `(6144, 1, 1)` 数组，3 个 Float32 与 2 个 BF16，合计 `98,304` bytes，28 层为 `2,752,512` bytes、`140` 次分配。BF16 单 token decode 现按 `intermediate_size` 预分配这块 scratch，28 层共用，reset 保留 storage；prefill 与 Float32 不创建它。同进程乘积逐位一致，复用调用为 `0` GPU bytes。一次 repeat 的重测 SHA256 为 `4aa2057607d940a12901bb3d71f8498a9fff1c6d548e597d07c8d7c3a22906de`。position `107 / 203 / 331` 的 `mlp_activation` 都是 `0`，整步都是 `7,811,209` bytes、`3,628` 次分配，没有新的线性头。最大常量 stage 变为 `qk_rope` 的 `2,265,088` bytes。32-token prefix 仍与 HF 相同，128/256 仍在 step 70 分叉。Chapter 48 于 2026-10-08 Closed。[`Chapter 49`](episodes/episode10_qwen3_vl_efficient_generation/chapter49_qwen3_vl_qk_rope.md) 拆开了单次 Q/K RoPE：Q 是 `53,760` bytes、`19` 次分配，K 是 `27,136` bytes、`19` 次分配，合计每层 `80,896 / 38`。BF16 单 token decode 现把同一串 BF16 舍入写进按 query heads 预分配的 scratch，28 层共用，K 使用 head 前缀，Q/K 输出保持两块，reset 保留 storage。共享的 `_bf16a_apply_rope` 未改。同进程结果逐位一致，复用调用为 `0` GPU bytes，驻留 scratch 为 `37,376` bytes。一次 repeat 的重测 SHA256 为 `d8726e41c1171fe42b823254bb0ccb3fde40baf547c700dd87bda228f0c398d8`。position `107 / 203 / 331` 的 `qk_rope` 都是 `0`，整步都是 `5,546,121` bytes、`2,564` 次分配，没有新的线性头。最大常量 stage 变为 `qk_norm` 的 `1,066,240` bytes。32-token prefix 仍与 HF 相同，128/256 仍在 step 70 分叉。Chapter 49 于 2026-10-08 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32。[`Chapter 50`](episodes/episode10_qwen3_vl_efficient_generation/chapter50_qwen3_vl_qk_norm.md) 拆开了 Q/K RMSNorm：Q 是 `25,216` bytes、`7` 次分配，K 是 `12,864` bytes、`7` 次分配。BF16 单 token decode 现用 `sum!` 和预分配 broadcast 重放，28 层共用，驻留 `27,200` bytes，复用调用为 `0` GPU bytes。一次 repeat 的重测 SHA256 为 `8f415d759aca2cf27a402c484c2c6c2c0a06624a25c64bceb6f74681f25afdad`。position `107 / 203 / 331` 的 `qk_norm` 都是 `0`，整步都是 `4,479,881` bytes、`2,172` 次分配。最大并列常量阶段变为 `pre_attention_norm` 与 `post_attention_norm`，各 `918,176` bytes。Chapter 50 于 2026-10-08 Closed。[`Chapter 51`](episodes/episode10_qwen3_vl_efficient_generation/chapter51_qwen3_vl_hidden_norm.md) 把 pre/post/final hidden RMSNorm 的大数组收进 `32,772` byte scratch。`pre_attention_norm` 与 `post_attention_norm` 各从 `918,176` 降到 `448`，`final_norm` 从 `32,792` 降到 `16`，剩下的是 `sum!` 在长度 `2048` 上的多 block partial。整步是 `2,611,649` bytes、`1,773` 次分配。重测 SHA256 为 `cb5b785c94655583dfe361923817ccb515ad2673bee849b164df2c80ec8a6be0`。最大常量 stage 变为 `mlp_gate_up_projection` 的 `688,576` bytes。Chapter 51 于 2026-10-08 Closed。[`Chapter 52`](episodes/episode10_qwen3_vl_efficient_generation/chapter52_qwen3_vl_gate_up.md) 把 gate/up GEMM 输出收进 scratch，该阶段从 `688,576` 降到 `448`，整步 `1,923,521` bytes，SHA256 `e39f1e52b76a0c965175c7591f8f2a9aad60255d3d0fdf434ce91a9c30d10399`。[`Chapter 53`](episodes/episode10_qwen3_vl_efficient_generation/chapter53_qwen3_vl_hidden_residual.md) 把两处 hidden residual 收进 scratch，两处都从 `688,352` 降到 `224`，整步 `547,265` bytes，SHA256 `73f44165347e1eae6628be1cc9c9b05f51bf86b8d496b34cb0a40474c08317a9`。最大阶段变为 `vocab_logits` 的 `303,880` bytes。32-token prefix 仍与 HF 相同，128/256 仍在 step 70 分叉。Chapter 52 与 Chapter 53 于 2026-10-08 Closed。[`Chapter 54`](episodes/episode10_qwen3_vl_efficient_generation/chapter54_qwen3_vl_tied_logits.md) 把 tied logits 收到 `8` bytes，整步 `243,393`。[`Chapter 55`](episodes/episode10_qwen3_vl_efficient_generation/chapter55_qwen3_vl_qkv.md) 把 QKV 投影收到 `672` bytes，整步 `14,017`。[`Chapter 56`](episodes/episode10_qwen3_vl_efficient_generation/chapter56_qwen3_vl_attention_softmax.md) 把 attention softmax 归约收掉，该阶段降到 `3,584`，整步 `10,433`。[`Chapter 57`](episodes/episode10_qwen3_vl_efficient_generation/chapter57_qwen3_vl_token_embedding.md) 把 token embedding 收到 `0`，整步 `6,328` bytes，SHA256 `dfaa168759d4beddc9e8db405cbcdf7a3a0896a83831a3f2df6b0335fd575742`。最大阶段是 attention 里两次 `batched_mul!`，每层各 `64` bytes。32-token prefix 仍与 HF 相同，128/256 仍在 step 70 分叉。Chapter 54—57 于 2026-10-08 Closed。[`Chapter 58`](episodes/episode10_qwen3_vl_efficient_generation/chapter58_qwen3_vl_batched_gemm.md) 核对了 attention 里每次 `batched_mul!` 的 `64` bytes：它是 8 个 KV head 各一次小 GEMM。strided batched GEMM 能降到 `8` bytes，但 sequence `331` 有一个元素差 `0.0625`，自由生成分叉回到 step 79，所以没有采纳。[`Chapter 59`](episodes/episode10_qwen3_vl_efficient_generation/chapter59_qwen3_vl_gemm_scalar.md) 保留 per-head 顺序，把同一条 `cublasGemmEx` 的 alpha/beta 换成进程内持久 device 标量。一次 repeat 的重测 SHA256 为 `c0bdb3d4fa6427bce41d8f42a95f075ec6c53331c10eed1d00a2aa5014a6298c`。position `107 / 203 / 331` 的 `attention`、`qkv_projection`、`mlp_gate_up_projection`、两处 residual 和 `vocab_logits` 都是 `0`，整步是 `1,168` bytes、`59` 次分配。32-token prefix 仍与 HF 相同，128/256 仍在 step 70 分叉。Chapter 59 于 2026-10-08 Closed。[`Chapter 60`](episodes/episode10_qwen3_vl_efficient_generation/chapter60_qwen3_vl_norm_partial.md) 复用 hidden RMSNorm 的多 block partial，launch configuration 与 `sum!` 相同。一次 repeat 的重测 SHA256 为 `b9e6d0ab4331d689d448ff8d03b7714d283c0553454f37f89b37abb43276361e`。`pre_attention_norm`、`post_attention_norm` 和 `final_norm` 都是 `0`，整步是 `256` bytes、`2` 次分配，只剩 `mrope_prepare`。Chapter 60 于 2026-10-08 Closed。[`Chapter 61`](episodes/episode10_qwen3_vl_efficient_generation/chapter61_qwen3_vl_mrope.md) 把单 token cos/sin 收进 `256` byte scratch。一次 repeat 的重测 SHA256 为 `8411b055efea353da282dc295558b5db99b6d088b7814a62673ce54ecc7d46b9`。position `107 / 203 / 331` 的最后一步都是 `0` bytes、`0` 次分配。256-token 生成只有第一次 decode 分配 `2,018,180` bytes、`56` 次，随后每步是 `0`。Chapter 61 于 2026-10-08 Closed。[`Chapter 62`](episodes/episode10_qwen3_vl_efficient_generation/chapter62_qwen3_vl_storage_overlap.md) 到 [`Chapter 67`](episodes/episode10_qwen3_vl_efficient_generation/chapter67_qwen3_vl_fused_mlp.md) 把 cache 重叠判断和 RoPE、QK norm、hidden norm、residual、MLP SiLU 收成不分配 GPU 字节的 kernel。联合重测 SHA256 为 `ebf007aafe96f34972d45a8429899acdcfd8781468e4f9b24611396ec9ab8b4a`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 分配从 `7,586,128` bytes 降到 `2,168,720`。128/256 仍在 step 70 分叉。Chapter 62—67 于 2026-10-09 Closed。[`Chapter 68`](episodes/episode10_qwen3_vl_efficient_generation/chapter68_qwen3_vl_fused_attention.md) 试过合成 attention softmax 的元素步，sequence `1 / 80 / 330 / 331` 的输出与广播路径全部不一致，所以没有留下。[`Chapter 69`](episodes/episode10_qwen3_vl_efficient_generation/chapter69_qwen3_vl_softmax_kernel.md) 把 scale、exp、weight 分成三次 kernel，`maximum!` 和 `sum!` 留在原处。sequence `1 / 80 / 330 / 331` 的 2048 个 attention 输出与广播路径逐位一致。一次 repeat 的重测 SHA256 为 `1d463083013c0076f62032731f14a02129e0eaced160ee09e4cdb87e79a5d638`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 分配从 `2,168,720` 降到 `1,817,040`。128/256 仍在 step 70 分叉。Chapter 69 于 2026-10-09 Closed。[`Chapter 70`](episodes/episode10_qwen3_vl_efficient_generation/chapter70_qwen3_vl_permute_kernel.md) 把 query、K/V、weight 和 context 的置换收成拷贝 kernel。sequence `1 / 80 / 330 / 331` 的 attention 输出与 `permutedims!` 逐位一致。一次 repeat 的重测 SHA256 为 `269aa7775f10056a8abe10a70f0180288db4b995b862e07a2f00761903e8244f`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `1,422,800`。128/256 仍在 step 70 分叉。Chapter 70 于 2026-10-09 Closed。[`Chapter 71`](episodes/episode10_qwen3_vl_efficient_generation/chapter71_qwen3_vl_qk_prepare.md) 把 QK norm 的升精度收成 kernel，除以 `head_dim` 写进归一化 kernel，`sum!` 改走缓存的同一条归约。query 与 key 和改前的 GPU 路径逐位一致。一次 repeat 的重测 SHA256 为 `ab40b3fee9c35b43385c32d5c70dbffff01f44ccfc548b76cd2ceac1bd8d1da6`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `1,126,224`。128/256 仍在 step 70 分叉。Chapter 71 于 2026-10-09 Closed。[`Chapter 72`](episodes/episode10_qwen3_vl_efficient_generation/chapter72_qwen3_vl_gemm_launch.md) 把 `cublasGemmEx` 的 device 地址、handle 和 BF16 数据类型收成持久对象，GEMM 数值与原来的调用逐位一致。一次 repeat 的重测 SHA256 为 `33a5f3d04f0bdc2cf405358585cec60a26607e0fe259453f331ca9452b36c355`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 从 `1,126,224` 降到 `873,104`。128/256 仍在 step 70 分叉。Chapter 72 于 2026-10-09 Closed。[`Chapter 73`](episodes/episode10_qwen3_vl_efficient_generation/chapter73_qwen3_vl_hidden_prepare.md) 把 hidden RMSNorm 的升精度和除以 `hidden_size` 收进 kernel，`2,048` 个元素与改前的 GPU 路径逐位一致。一次 repeat 的重测 SHA256 为 `aa375cd1d1ea25041f1bf50259838af4c0f176253c77b90b4a6d794d34861fa0`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `677,920`。128/256 仍在 step 70 分叉。Chapter 73 于 2026-10-09 Closed。[`Chapter 74`](episodes/episode10_qwen3_vl_efficient_generation/chapter74_qwen3_vl_attention_max.md) 把 attention 的 `maximum!` 换成逐 head 顺序扫描，16 个最大值与 `maximum!` 逐位一致。一次 repeat 的重测 SHA256 为 `030d937ac838355235bed889beac2720c496a1707b6e0db364a06421e6c28d2a`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 从 `677,920` 降到 `617,440`。128/256 仍在 step 70 分叉。Chapter 74 于 2026-10-09 Closed。[`Chapter 75`](episodes/episode10_qwen3_vl_efficient_generation/chapter75_qwen3_vl_batched_pointer.md) 用 stride 偏移代替 per-head GEMM 的 `view`，score 和 context 与逐头路径逐位一致。一次 repeat 的重测 SHA256 为 `8cfa7b7f67eb1f0c241b751d6a047a68c997e1e25db81a7d58143eca6485beae`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 从 `617,440` 降到 `581,600`。128/256 仍在 step 70 分叉。Chapter 75 于 2026-10-09 Closed。[`Chapter 76`](episodes/episode10_qwen3_vl_efficient_generation/chapter76_qwen3_vl_abs2_plan.md) 把 abs2 归约计划收成具体类型，query、key 前缀和 hidden 长度 `2048` 与 `sum!` 逐位一致。一次 repeat 的重测 SHA256 为 `7aad1e4a7a720fe31136200fd016125e0ed48d002e073b62ed4e16f1060d6fd1`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `513,152`。128/256 仍在 step 70 分叉。Chapter 76 于 2026-10-09 Closed。[`Chapter 77`](episodes/episode10_qwen3_vl_efficient_generation/chapter77_qwen3_vl_kv_write.md) 把单 token 的 K/V `copyto!` 换成拷贝 kernel，整段 cache 与 `copyto!` 逐位一致。一次 repeat 的重测 SHA256 为 `20917f6fd9f56e3f2cfa8752c14f857d7d72ad99268c35ac6dc16a17347fc792`。GPU 最后一步仍是 `0`。256-token 稳态一步的 CPU 从 `513,152` 降到 `441,024`。128/256 仍在 step 70 分叉。Chapter 77 于 2026-10-09 Closed。[`Chapter 78`](episodes/episode10_qwen3_vl_efficient_generation/chapter78_qwen3_vl_attention_sum.md) 把 attention softmax 分母换成与 `sum!` 相同的单 block warp 树。sequence `1:331` 的 16 个分母逐位一致。一次 repeat 的重测 SHA256 为 `ea2340ed9ab2231f79a1e93490d72c2cd17b5411e51b8a2f2dda00c93aed0290`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `424,896`。128/256 仍在 step 70 分叉。Chapter 78 于 2026-10-09 Closed。[`Chapter 79`](episodes/episode10_qwen3_vl_efficient_generation/chapter79_qwen3_vl_qk_abs2_ref.md) 把 Q/K 的 abs2 计划放进具体 `Ref`，query 与 key 都和 `sum!(abs2)` 逐位一致。一次 repeat 的重测 SHA256 为 `10da9cdb7e18588ce9431f3a8dcc9b719a9062ea12d53cb107304f1d4396fcc2`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `415,936`。128/256 仍在 step 70 分叉。Chapter 79 于 2026-10-09 Closed。[`Chapter 80`](episodes/episode10_qwen3_vl_efficient_generation/chapter80_qwen3_vl_qk_scale.md) 复用 Q/K scale 的 reshape，归一化输出与现做 reshape 逐位一致。一次 repeat 的重测 SHA256 为 `9105965aca4d2c296b5f41b34f4820af00a60ee277153fb38db3dc0ed129fb50`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `415,744`。128/256 仍在 step 70 分叉。Chapter 80 于 2026-10-09 Closed。[`Chapter 81`](episodes/episode10_qwen3_vl_efficient_generation/chapter81_qwen3_vl_hidden_tail.md) 把 hidden abs2 的 4 块尾部换成同一条 warp 树，整段归约仍和 `sum!(abs2)` 逐位一致。一次 repeat 的重测 SHA256 为 `73e26bcfc57fea24cd2ba006b1aa51fe2ca5b245bb73f00c32766f6151dd9721`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `394,768`。128/256 仍在 step 70 分叉。Chapter 81 于 2026-10-09 Closed。[`Chapter 82`](episodes/episode10_qwen3_vl_efficient_generation/chapter82_qwen3_vl_kv_pair.md) 把 K/V 的两次 scratch 拷贝和两次 cache 写回收成各一次启动，整段 cache 与原来的路径逐位一致。一次 repeat 的重测 SHA256 为 `adbfdda29a4aa59a751cd48f5547822b8d21fd947225efdd5b28225a68e9da6c`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `388,496`。128/256 仍在 step 70 分叉。Chapter 82 于 2026-10-09 Closed。[`Chapter 83`](episodes/episode10_qwen3_vl_efficient_generation/chapter83_qwen3_vl_rope_pair.md) 把 Q/K RoPE 收成一次启动，输出与两次单张量 kernel 逐位一致。一次 repeat 的重测 SHA256 为 `39f8c6ab8f0320a24c27c7f5af400ea98c45322fe91282be5893fbc96ca80fad`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `384,464`。128/256 仍在 step 70 分叉。Chapter 83 于 2026-10-09 Closed。[`Chapter 84`](episodes/episode10_qwen3_vl_efficient_generation/chapter84_qwen3_vl_attn_prepare.md) 把 query 载入和 K/V 拷贝收成一次启动，sequence `1 / 80 / 331` 与原来的两次 kernel 逐位一致。一次 repeat 的重测 SHA256 为 `fe36b8825d6582c932c9bf264db617d04a1276bff0210987320c78f001d54a35`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `381,328`。128/256 仍在 step 70 分叉。Chapter 84 于 2026-10-09 Closed。[`Chapter 85`](episodes/episode10_qwen3_vl_efficient_generation/chapter85_qwen3_vl_weight_perm.md) 把 softmax 权重和它的置换收成一次启动，sequence `1 / 80 / 331` 与原来的两次 kernel 逐位一致。一次 repeat 的重测 SHA256 为 `922a55bc3533657cc5a09278239cd6e64d20c443147215edd441ab69b58fcda7`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `377,744`。128/256 仍在 step 70 分叉。Chapter 85 于 2026-10-09 Closed。[`Chapter 86`](episodes/episode10_qwen3_vl_efficient_generation/chapter86_qwen3_vl_qk_fused.md) 把 Q/K RMSNorm 收成一次启动，输出和 `mean_square` 与两条单张量路径逐位一致。一次 repeat 的重测 SHA256 为 `1f6e990c7b7e060edd280755d60ff385279370538e3f81a038e71eeaa78d9f3c`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `365,648`。128/256 仍在 step 70 分叉。Chapter 86 于 2026-10-09 Closed。[`Chapter 87`](episodes/episode10_qwen3_vl_efficient_generation/chapter87_qwen3_vl_softmax.md) 把 attention softmax 收成一次启动，sequence `1 / 80 / 330 / 331` 与五次 kernel 逐位一致。一次 repeat 的重测 SHA256 为 `9d41f7461c0387d88d2333f6c9184108380140695af958ca2c6940af7673c331`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `344,144`。128/256 仍在 step 70 分叉。Chapter 87 于 2026-10-09 Closed。[`Chapter 88`](episodes/episode10_qwen3_vl_efficient_generation/chapter88_qwen3_vl_mrope_tables.md) 复用 mRoPE 的 inv frequency 和 host cos/sin 缓冲，与原来的频率函数逐位一致。一次 repeat 的重测 SHA256 为 `9d3a146875250b9dcfa4ded7b7c617620903cd20f21279d71973660b0a9965f5`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `342,672`。128/256 仍在 step 70 分叉。Chapter 88 于 2026-10-09 Closed。[`Chapter 89`](episodes/episode10_qwen3_vl_efficient_generation/chapter89_qwen3_vl_gemm_token.md) 让单 token GEMM 直接使用 `(out, 1, 1)` 的 stride，输出与 reshape 路径逐位一致。一次 repeat 的重测 SHA256 为 `4c20846e26ec45e49530b9e5568a7f0f75f15741a84154ac5834030cd1d896a6`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `312,208`。128/256 仍在 step 70 分叉。Chapter 89 于 2026-10-09 Closed。[`Chapter 90`](episodes/episode10_qwen3_vl_efficient_generation/chapter90_qwen3_vl_hidden_fused.md) 把长度 `2048` 的 hidden RMSNorm 收成两次 kernel，输出和 `mean_square` 与原来的路径逐位一致。一次 repeat 的重测 SHA256 为 `5cea2add288724b3126c025c3ca3f0ca05352ea5d6f387288516a292d77f6ccf`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `297,952`。128/256 仍在 step 70 分叉。Chapter 90 于 2026-10-09 Closed。[`Chapter 91`](episodes/episode10_qwen3_vl_efficient_generation/chapter91_qwen3_vl_softmax_launch.md) 把 attention softmax 的 kernel 留在具体 `Ref` 里，输出与五次 kernel 逐位一致。一次 repeat 的重测 SHA256 为 `00534ab94c2fa492f615082b041b007f042cf72e0f907bb2a5f19ec8d0d4ea09`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `288,544`。128/256 仍在 step 70 分叉。Chapter 91 于 2026-10-09 Closed。[`Chapter 92`](episodes/episode10_qwen3_vl_efficient_generation/chapter92_qwen3_vl_gemm_context.md) 让 `cublasGemmEx` 不再每次查询 context，输出与原来的包装逐位一致。一次 repeat 的重测 SHA256 为 `5ca785fc6469ce8cd9abc963e9a7a362126eb2f01bf3fb490e5bcf272ab708e3`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `278,224`。128/256 仍在 step 70 分叉。Chapter 92 于 2026-10-09 Closed。[`Chapter 93`](episodes/episode10_qwen3_vl_efficient_generation/chapter93_qwen3_vl_query_matrix.md) 复用 attention query 的 reshape，query 和整段 K/V 与原来的载入路径逐位一致。一次 repeat 的重测 SHA256 为 `5337c63eef2bf9bfaacdd1929ee173744b7acc6cfac967f87310299341895fca`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `275,536`。128/256 仍在 step 70 分叉。Chapter 93 于 2026-10-09 Closed。[`Chapter 94`](episodes/episode10_qwen3_vl_efficient_generation/chapter94_qwen3_vl_hidden_single.md) 把长度 `2048` 的 hidden RMSNorm 收成一次启动，output 和 `mean_square` 与 `sum!(abs2)` 路径逐位一致。一次 repeat 的重测 SHA256 为 `9e122b995b02a9c2d85b6b1ae67491aa8ea541adb581160493d00d30f398bd10`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `266,416`。128/256 仍在 step 70 分叉。Chapter 94 于 2026-10-09 Closed。[`Chapter 95`](episodes/episode10_qwen3_vl_efficient_generation/chapter95_qwen3_vl_softmax_raw.md) 直接启动 attention softmax，输出与五次 kernel 逐位一致。一次 repeat 的重测 SHA256 为 `c1f8e35ac1c364dd29d19c2814e1198406e3133fee7cec71d215bdea99463d9b`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `260,144`。128/256 仍在 step 70 分叉。Chapter 95 于 2026-10-09 Closed。[`Chapter 96`](episodes/episode10_qwen3_vl_efficient_generation/chapter96_qwen3_vl_attn_raw.md) 直接启动 attention 的准备和 context 写回，输出与原来的路径逐位一致。一次 repeat 的重测 SHA256 为 `24cd654c35811cc9375573995687bbfc47fb207237a28d2b9b1d7d8f0b616896`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `250,288`。128/256 仍在 step 70 分叉。Chapter 96 于 2026-10-09 Closed。[`Chapter 97`](episodes/episode10_qwen3_vl_efficient_generation/chapter97_qwen3_vl_hidden_raw.md) 直接启动 hidden RMSNorm，output 和 `mean_square` 与 `sum!(abs2)` 路径逐位一致。一次 repeat 的重测 SHA256 为 `dc1a6db24f75ade00da6e847ca52996b11d3770537823b755cf2519003ab08db`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `240,256`。128/256 仍在 step 70 分叉。Chapter 97 于 2026-10-09 Closed。[`Chapter 98`](episodes/episode10_qwen3_vl_efficient_generation/chapter98_qwen3_vl_residual_raw.md) 直接启动 residual 加法，输出与逐元素 `BFloat16(Float32 + Float32)` 逐位一致。一次 repeat 的重测 SHA256 为 `3db90548a5f9e730f543a5db2dd4885817d8b325d2b198407a090d404c3a9d2b`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `231,296`。128/256 仍在 step 70 分叉。Chapter 98 于 2026-10-09 Closed。[`Chapter 99`](episodes/episode10_qwen3_vl_efficient_generation/chapter99_qwen3_vl_qkv_matrix.md) 复用 QKV 的 reshape，结果与每次现做的 reshape 逐位一致。一次 repeat 的重测 SHA256 为 `e1f0049928c88d1aa76b452ac8ca9400266bbd526717d9218eb572384036f1bf`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `223,232`。128/256 仍在 step 70 分叉。Chapter 99 于 2026-10-09 Closed。[`Chapter 100`](episodes/episode10_qwen3_vl_efficient_generation/chapter100_qwen3_vl_qk_raw.md) 直接启动 QK RMSNorm，query、key 和 `mean_square` 与两条单张量路径逐位一致。一次 repeat 的重测 SHA256 为 `cc01142c0d717ac61f2e769e90e88ff6f0a6c41a34311fdd33833c0e8ef1e84d`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `211,776`。128/256 仍在 step 70 分叉。Chapter 100 于 2026-10-09 Closed。[`Chapter 101`](episodes/episode10_qwen3_vl_efficient_generation/chapter101_qwen3_vl_rope_raw.md) 直接启动 QK RoPE，输出与两条单张量 kernel 逐位一致。一次 repeat 的重测 SHA256 为 `4eb335b744abf30c86693f3faf560c4d6d45b6a4908ac878d414d67bc37fb104`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `205,952`。128/256 仍在 step 70 分叉。Chapter 101 于 2026-10-09 Closed。[`Chapter 102`](episodes/episode10_qwen3_vl_efficient_generation/chapter102_qwen3_vl_kv_raw.md) 直接启动单 token K/V 写入，整段 cache 与 `copyto!` 逐位一致。一次 repeat 的重测 SHA256 为 `545067cbab352dc90671bfa184b221e01c9b51c7cebdd18154a3894459992cc2`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `201,024`。128/256 仍在 step 70 分叉。Chapter 102 于 2026-10-09 Closed。[`Chapter 103`](episodes/episode10_qwen3_vl_efficient_generation/chapter103_qwen3_vl_mlp_raw.md) 直接启动 MLP SiLU，乘积与原来的舍入公式逐位一致。一次 repeat 的重测 SHA256 为 `7b293b12258a3be217777064f9d1b4ad2d3e534c03ff2fb05a952eb0c7d8d576`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `196,544`。128/256 仍在 step 70 分叉。Chapter 103 于 2026-10-09 Closed。[`Chapter 104`](episodes/episode10_qwen3_vl_efficient_generation/chapter104_qwen3_vl_stage_inline.md) 在没有 profiler 时直接执行 decode stage。一次 repeat 的重测 SHA256 为 `942e68a633d89d896a587e7c7786f03da1a293ef0da916df20f0cf35e2e9e125`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `129,600`，`107 / 203` 是 `129,616`。128/256 仍在 step 70 分叉。Chapter 104 于 2026-10-09 Closed。[`Chapter 105`](episodes/episode10_qwen3_vl_efficient_generation/chapter105_qwen3_vl_decode_block.md) 在没有 profiler 时让 BF16 单 token 层只走热路径。一次 repeat 的重测 SHA256 为 `414590cfcf94ced3dd4d15f83cdd5a392e8bd584d07e2d4f52d6dc516c894135`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `22,080`，`107 / 203` 是 `22,096`。128/256 仍在 step 70 分叉。Chapter 105 于 2026-10-09 Closed。[`Chapter 106`](episodes/episode10_qwen3_vl_efficient_generation/chapter106_qwen3_vl_decode_layers.md) 把 28 层热路径收成一次调用。一次 repeat 的重测 SHA256 为 `8e06c526e0bd0c6a12572979034dccd8c0a38475d10a525411b5c1dab547bb6b`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `16,768`，`107 / 203` 是 `16,784`。128/256 仍在 step 70 分叉。Chapter 106 于 2026-10-09 Closed。[`Chapter 107`](episodes/episode10_qwen3_vl_efficient_generation/chapter107_qwen3_vl_seen_storage.md) 复用 cache 重叠检查的数组。一次 repeat 的重测 SHA256 为 `0e9e3ec5332667677e006ddda68de743ff39071effd1bdcdae4624ad7eae3273`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `13,344`，`107 / 203` 是 `13,360`。128/256 仍在 step 70 分叉。Chapter 107 于 2026-10-09 Closed。[`Chapter 108`](episodes/episode10_qwen3_vl_efficient_generation/chapter108_qwen3_vl_decode_pack.md) 把 blocks、embedding、final norm 和 spec 留在 cache 上的可变包装里，稳态调用不再拷贝整份参数。一次 repeat 的重测 SHA256 为 `192477eaa948f93a095264f64205930cbaa87b75f8570e9eee22c25256b4f22b`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `10,272`，`107 / 203` 是 `10,288`。128/256 仍在 step 70 分叉。Chapter 108 于 2026-10-09 Closed。[`Chapter 109`](episodes/episode10_qwen3_vl_efficient_generation/chapter109_qwen3_vl_time_decode.md) 把长生成的 decode 计时放进小函数，计时不再捕获整份参数元组。一次 repeat 的重测 SHA256 为 `d82e5e953538c6d1631e09ac9bfe887325439f4055831627371c1378dbfa74aa`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `7,200`，`107 / 203` 是 `7,216`。128/256 仍在 step 70 分叉。Chapter 109 于 2026-10-09 Closed。[`Chapter 110`](episodes/episode10_qwen3_vl_efficient_generation/chapter110_qwen3_vl_embedding_copy.md) 直接拷贝 token embedding 的一列。一次 repeat 的重测 SHA256 为 `ddd117e0443de28401032c581f353bfcdf8f983894b3a2a42ec2d01a5bb3655b`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `5,344`，`107 / 203` 是 `5,360`。128/256 仍在 step 70 分叉。Chapter 110 于 2026-10-09 Closed。[`Chapter 111`](episodes/episode10_qwen3_vl_efficient_generation/chapter111_qwen3_vl_mrope_fields.md) 让 mRoPE 只接收 `head_dim`、`rope_theta` 和 `mrope_section`。一次 repeat 的重测 SHA256 为 `a0cd3dc851bc37e61cf7e6d978514651fbcf51ae340b3e91ee461bc5d1f6778d`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `5,248`，`107 / 203` 是 `5,264`。128/256 仍在 step 70 分叉。Chapter 111 于 2026-10-09 Closed。[`Chapter 112`](episodes/episode10_qwen3_vl_efficient_generation/chapter112_qwen3_vl_decode_ready.md) 把 scratch 留在具体类型的包装里，后面的步不再走 ensure。一次 repeat 的重测 SHA256 为 `232a29ef3afb41f19c443d3aa2a5006cf13691c8e232afb609ea7b2422ed644d`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `4,400`，`107 / 203` 是 `4,416`。128/256 仍在 step 70 分叉。Chapter 112 于 2026-10-09 Closed。[`Chapter 113`](episodes/episode10_qwen3_vl_efficient_generation/chapter113_qwen3_vl_mrope_copy.md) 直接把 mRoPE 的主机表抄到设备。一次 repeat 的重测 SHA256 为 `c29c0a498bb5eb7f421effdc7212f3205599d968fedc39e13fce7670602def1d`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `4,336`，`107 / 203` 是 `4,352`。128/256 仍在 step 70 分叉。Chapter 113 于 2026-10-09 Closed。[`Chapter 114`](episodes/episode10_qwen3_vl_efficient_generation/chapter114_qwen3_vl_tied_matrix.md) 复用 tied logits 的两张矩阵。一次 repeat 的重测 SHA256 为 `791f7e29a744f4402f061e12dc81ab1c6cc01ee386fa227ff7a04c8415387cb3`。GPU 最后一步仍是 `0`。position `331` 的 CPU 是 `4,176`，`107 / 203` 是 `4,192`。128/256 仍在 step 70 分叉。Chapter 114 于 2026-10-09 Closed。[`Chapter 115`](episodes/episode10_qwen3_vl_efficient_generation/chapter115_qwen3_vl_ready_loop.md) 让稳态循环只进入一次具体包装。一次 repeat 的重测 SHA256 为 `4caaf5d2593f99549eb761f7285bd1d9e4911bba253ed76e33739a2c6145bd3c`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `4,144`。128/256 仍在 step 70 分叉。Chapter 115 于 2026-10-09 Closed。[`Chapter 116`](episodes/episode10_qwen3_vl_efficient_generation/chapter116_qwen3_vl_ready_timer.md) 让稳态计时不再包一层 `@sync`。一次 repeat 的重测 SHA256 为 `36246c5cc9e2d2e47fc1392db105143c6375c87f46109ac803cb65f41699576a`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 都是 `0`。128/256 仍在 step 70 分叉。Chapter 116 于 2026-10-09 Closed。[`Chapter 117`](episodes/episode10_qwen3_vl_efficient_generation/chapter117_qwen3_vl_top_two.md) 用线性扫描代替主机选择的全长排序。一次 repeat 的重测 SHA256 为 `978dd531c9f64d4f0deda0237ce67d62db75712d312bb6406826da636112a02e`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。256-token 主机选择从 `2,739,400` 降到 `308,232`。128/256 仍在 step 70 分叉。Chapter 117 于 2026-10-09 Closed。[`Chapter 118`](episodes/episode10_qwen3_vl_efficient_generation/chapter118_qwen3_vl_logit_copy.md) 复用一块主机 logits 缓冲。一次 repeat 的重测 SHA256 为 `1a5ee12eadee76b467864460e202d2a371532eb5637337e1c06056abc882722c`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。256-token 主机选择从 `308,232` 降到 `0`。128/256 仍在 step 70 分叉。Chapter 118 于 2026-10-09 Closed。[`Chapter 119`](episodes/episode10_qwen3_vl_efficient_generation/chapter119_qwen3_vl_ready_install.md) 让第一次 decode 沿用 pack 里的 blocks。一次 repeat 的重测 SHA256 为 `ec735216c159c84be0712a9bbe46c35df4600d4bf40e5a5eb7c35667f0d1bbc2`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `40,368` 降到 `37,664`。128/256 仍在 step 70 分叉。Chapter 119 于 2026-10-09 Closed。[`Chapter 120`](episodes/episode10_qwen3_vl_efficient_generation/chapter120_qwen3_vl_attention_bytes.md) 让 attention scratch 的字节核对不再装箱。一次 repeat 的重测 SHA256 为 `16645b1138ca6369ca3a0b386ad53422680ae645765a2cc1addbf27d76abebcf`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `37,664` 降到 `35,904`。128/256 仍在 step 70 分叉。Chapter 120 于 2026-10-09 Closed。[`Chapter 121`](episodes/episode10_qwen3_vl_efficient_generation/chapter121_qwen3_vl_attention_pack.md) 让 attention scratch 的 13 块数组共用两块存储。一次 repeat 的重测 SHA256 为 `bab6018c177ba1083c6aa1a7e956180d6156b582e0bdd317fa53d65f1f800708`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `35,904` 降到 `34,304`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `56` 降到 `45`。128/256 仍在 step 70 分叉。Chapter 121 于 2026-10-09 Closed。[`Chapter 122`](episodes/episode10_qwen3_vl_efficient_generation/chapter122_qwen3_vl_rope_pack.md) 让 QK RoPE scratch 的 12 块数组共用两块存储。一次 repeat 的重测 SHA256 为 `1a3c49ac4089ae92e1365725899c42fdea28cc98328b0112816e47348944ad97`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `34,304` 降到 `32,864`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `45` 降到 `35`。128/256 仍在 step 70 分叉。Chapter 122 于 2026-10-09 Closed。[`Chapter 123`](episodes/episode10_qwen3_vl_efficient_generation/chapter123_qwen3_vl_qk_norm_pack.md) 让 QK norm scratch 的 7 块数组共用两块存储。一次 repeat 的重测 SHA256 为 `802f5ab3a2f4499dfff4f5b7de66b639145ae70a950128ec592976e69edf434f`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `32,864` 降到 `32,224`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `35` 降到 `30`。128/256 仍在 step 70 分叉。Chapter 123 于 2026-10-09 Closed。[`Chapter 124`](episodes/episode10_qwen3_vl_efficient_generation/chapter124_qwen3_vl_hidden_norm_pack.md) 让 hidden norm scratch 的 6 块数组共用两块存储。一次 repeat 的重测 SHA256 为 `02074e31b3194d537e593cc6289178fb862cd088544710a6d8958db55a75bccc`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `32,224` 降到 `31,744`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `30` 降到 `26`。128/256 仍在 step 70 分叉。Chapter 124 于 2026-10-09 Closed。[`Chapter 125`](episodes/episode10_qwen3_vl_efficient_generation/chapter125_qwen3_vl_mlp_pack.md) 让 MLP activation scratch 的 5 块数组共用两块存储。一次 repeat 的重测 SHA256 为 `7ffc03b19d4421bd06c3a98c583664b2765261adeab657554d01bfdfde9353d2`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `31,744` 降到 `31,424`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `26` 降到 `23`。128/256 仍在 step 70 分叉。Chapter 125 于 2026-10-09 Closed。[`Chapter 126`](episodes/episode10_qwen3_vl_efficient_generation/chapter126_qwen3_vl_residual_pack.md) 让 hidden residual scratch 的 4 块数组共用两块存储。一次 repeat 的重测 SHA256 为 `6db4aa2978fc8e80b064352f4968d6ccbeb236c6057f852244907eb84cff5336`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `31,424` 降到 `31,264`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `23` 降到 `21`。128/256 仍在 step 70 分叉。Chapter 126 于 2026-10-09 Closed。[`Chapter 127`](episodes/episode10_qwen3_vl_efficient_generation/chapter127_qwen3_vl_ready_pack.md) 让 ready 只留着 pack，不再拷贝 blocks。一次 repeat 的重测 SHA256 为 `e5f49acc926b4b205186f93ed9f42c8e3c21583ffc5f1b4c01085e6f6594ed73`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `31,264` 降到 `25,856`。128/256 仍在 step 70 分叉。Chapter 127 于 2026-10-09 Closed。[`Chapter 128`](episodes/episode10_qwen3_vl_efficient_generation/chapter128_qwen3_vl_first_timer.md) 让第一次 decode 的计时不再包一层 `@sync`。一次 repeat 的重测 SHA256 为 `ee02b9b657eaef91346f255c6c2401ff1ba2a4e92f5756d6f8ef4952e7ce4016`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `25,856` 降到 `21,712`。128/256 仍在 step 70 分叉。Chapter 128 于 2026-10-09 Closed。[`Chapter 129`](episodes/episode10_qwen3_vl_efficient_generation/chapter129_qwen3_vl_cache_pack.md) 让参数 pack 随 cache 创建。一次 repeat 的重测 SHA256 为 `137d69319e472b2faaf15ca5e89b097ebf87d09142d668a64fec64ba12b677c5`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `21,712` 降到 `19,024`。128/256 仍在 step 70 分叉。Chapter 129 于 2026-10-09 Closed。[`Chapter 130`](episodes/episode10_qwen3_vl_efficient_generation/chapter130_qwen3_vl_bf16_tails.md) 让 QKV、gate/up、mRoPE、token embedding 和 tied logits 这 9 块 BF16 数组共用一块存储。一次 repeat 的重测 SHA256 为 `31ee2e77b9a8bb327e803e73521791ba66eff6e5abb6e0b6770b89ca7b89c469`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `19,024` 降到 `17,872`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `21` 降到 `13`。128/256 仍在 step 70 分叉。Chapter 130 于 2026-10-09 Closed。[`Chapter 131`](episodes/episode10_qwen3_vl_efficient_generation/chapter131_qwen3_vl_decode_workspace.md) 让全部 decode scratch 切自一块 BF16 和一块 Float32。一次 repeat 的重测 SHA256 为 `2bc4e279c7355bd436203dd0982ce47b88b07c837d99911eecab08a0f49b8487`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `17,872` 降到 `14,912`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数从 `13` 降到 `2`。128/256 仍在 step 70 分叉。Chapter 131 于 2026-10-09 Closed。[`Chapter 132`](episodes/episode10_qwen3_vl_efficient_generation/chapter132_qwen3_vl_param_reuse.md) 让新的 scratch 复用已经建好的 kernel 参数盒。一次 repeat 的重测 SHA256 为 `1fb6be933ff633abbcd6c6126cf3924496534843d9871915d929efd07d97138b`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。128/256 的第一次 decode CPU 从 `14,912` 降到 `9,168`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。128/256 仍在 step 70 分叉。Chapter 132 于 2026-10-09 Closed。[`Chapter 133`](episodes/episode10_qwen3_vl_efficient_generation/chapter133_qwen3_vl_shared_ref.md) 让 scratch 切片共用父缓冲的引用。一次 repeat 的重测 SHA256 为 `103dc1d18457d27054ddad1215f1d0b777b98694747e9b426f5101e0cc9230dd`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `9,168` 降到 `7,408`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。128/256 仍在 step 70 分叉。Chapter 133 于 2026-10-10 Closed。[`Chapter 134`](episodes/episode10_qwen3_vl_efficient_generation/chapter134_qwen3_vl_reshape_reuse.md) 让 QKV、tied、query 和 attention 投影复用已经建好的 reshape。一次 repeat 的重测 SHA256 为 `92cce38e05d6123d6f55f4a520cbc4c7df36ce3be53339690296fafa904cb17a`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `7,408` 降到 `6,768`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。128/256 仍在 step 70 分叉。Chapter 134 于 2026-10-10 Closed。[`Chapter 135`](episodes/episode10_qwen3_vl_efficient_generation/chapter135_qwen3_vl_slice_reuse.md) 让后来的请求复用第一次 decode 的 56 张 scratch 切片，只改指针和形状。一次 repeat 的重测 SHA256 为 `526066a3cdf57673e5384c36a625c1acd2861a451a5dd47a24c1c5f9af48640b`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `6,768` 降到 `3,264`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。128/256 仍在 step 70 分叉。Chapter 135 于 2026-10-10 Closed。[`Chapter 136`](episodes/episode10_qwen3_vl_efficient_generation/chapter136_qwen3_vl_shell_ready.md) 让后来的请求把复用的 scratch 直接装进 Ready，不再装进 `Any` 字段。一次 repeat 的重测 SHA256 为 `1cad8aca2a56b0149cd8533d45bb3d3230e1b16529216408bf1c8caa408454bf`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `3,264` 降到 `1,312`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。128/256 仍在 step 70 分叉。Chapter 136 于 2026-10-10 Closed。[`Chapter 137`](episodes/episode10_qwen3_vl_efficient_generation/chapter137_qwen3_vl_ready_reuse.md) 让后来的请求复用同一个 Ready，只换新容量的 attention scratch。一次 repeat 的重测 SHA256 为 `72409ccf67d9ceb0848d2a1de2fc82e7aa0a2c654ac81a66d336faa3a19e1365`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `1,312` 降到 `800`。256-token 第一次 decode 的 GPU 字节仍是 `2,018,180`，分配次数仍是 `2`。128/256 仍在 step 70 分叉。Chapter 137 于 2026-10-10 Closed。[`Chapter 138`](episodes/episode10_qwen3_vl_efficient_generation/chapter138_qwen3_vl_parent_reuse.md) 让后来的请求在已有父缓冲装得下时不再重新分配。一次 repeat 的重测 SHA256 为 `1111c98b93bca2cd344bb4cc4468898b8d2a77fb9b5dc4ceebb21e48b80a3ccd`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `800` 降到 `352`。这三次的第一次 decode GPU 字节都降到 `0`，分配次数都从 `2` 降到 `0`。128/256 仍在 step 70 分叉。Chapter 138 于 2026-10-10 Closed。[`Chapter 139`](episodes/episode10_qwen3_vl_efficient_generation/chapter139_qwen3_vl_attention_capacity.md) 让后来的请求原地改 attention scratch 的 `capacity`。一次 repeat 的重测 SHA256 为 `d3597accee924dba321e9252a6f9411fbd6838152971d5a9c28302ba1a3fca42`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `352` 降到 `192`。第一次 decode 的 GPU 字节仍是 `0`，分配次数仍是 `0`。128/256 仍在 step 70 分叉。Chapter 139 于 2026-10-10 Closed。[`Chapter 140`](episodes/episode10_qwen3_vl_efficient_generation/chapter140_qwen3_vl_reuse_entry.md) 让复用入口不再装箱 text spec。一次 repeat 的重测 SHA256 为 `65ce9f34941b20837d9aeae43badbf13e7bc03366a1ba0c1a26ce8303bda0bf4`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `192` 降到 `48`。第一次 decode 的 GPU 字节仍是 `0`，分配次数仍是 `0`。128/256 仍在 step 70 分叉。Chapter 140 于 2026-10-10 Closed。[`Chapter 141`](episodes/episode10_qwen3_vl_efficient_generation/chapter141_qwen3_vl_static_ready.md) 用 BF16 Ready 的具体类型把 steady 调用收成静态调用。一次 repeat 的重测 SHA256 为 `f9a66705ccb388606f478839ac20770733c0c008905ccdcd53f35ee599362831`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `48` 降到 `32`。第一次 decode 的 GPU 字节仍是 `0`，分配次数仍是 `0`。128/256 仍在 step 70 分叉。Chapter 141 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32。2026-10-10 Chapter 142 让第一次 decode 的计时窗口和稳态步一样，直接调用具体 Ready。一次 repeat 的重测 SHA256 为 `c838c5f037c16a35820eb45aa8fbe7d93139a519ab7fac1f3946e6947053ccc6`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 都从 `32` 降到 `0`。第一次 decode 的 GPU 字节仍是 `0`，分配次数仍是 `0`。128/256 仍在 step 70 分叉。Chapter 142 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32。2026-10-10 Chapter 143 让 GPU 上的 BF16 转 Float32 直接 `copyto!`。一次 repeat 的重测 SHA256 为 `f132e3624ccb19b175babe19eafd447c3300356e738edeada965fc11a6a4f0ad`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 仍是 `0`。256 的 prefill CPU 从 `8,007,336` 降到 `6,918,616`。prefill GPU 仍是 `858,377,949` bytes、`4240` 次。128/256 仍在 step 70 分叉。Chapter 143 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32。2026-10-10 Chapter 144 让连续 GPU 数组的 BF16 转 Float32 复用同一个 kernel。一次 repeat 的重测 SHA256 为 `25f498529f6e84e7a8e2902b5e02c79e5fb62519a1472e5e015d8b0fcb9ab0a7`。GPU 最后一步仍是 `0`。position `107 / 203 / 331` 的 CPU 仍是 `0`。32/128/256 的第一次 decode CPU 仍是 `0`。256 的 prefill CPU 从 `6,918,616` 降到 `5,657,880`。prefill GPU 仍是 `858,377,949` bytes、`4240` 次。128/256 仍在 step 70 分叉。Chapter 144 于 2026-10-10 Closed。Episode 10 保持 Open。最终 logits 没有升成 Float32。

2026-08-23 的隔离复核中，默认 `Pkg.test()` 为 `9,553 passed`、
`1 intentional broken`、`0 failure / 0 error`；Episode 10 为 `359 / 359`。
CI 使用的 Chapter 05 Reactant/XLA CPU 独立入口另计 `7 / 7`。唯一 broken 仍是
未设置真实 Qwen3-VL 模型目录时的 Chapter 43 checkpoint 门禁。真实 Chapter 47
长生成 benchmark 不属于默认测试；2026-08-23 的复核没有在缺少 reference 时伪造
profile，2026-10-08 的真实运行记录在上一段，结果是 correctness blocker。

[`Chapter 46 — Qwen3-VL bounded static KV cache 与可复用 generation state`](episodes/episode10_qwen3_vl_efficient_generation/chapter46_qwen3_vl_static_cache.md) 已于 2026-08-21 Closed，并开启 [`Episode 10 — Qwen3-VL 高效生成`](episodes/episode10_qwen3_vl_efficient_generation/README.md)。每层 K/V 预分配 `(head_dim, kv_heads, capacity, batch)`，低层 `capacity` 必填；prefill/decode/reset 只改变 valid prefix 与 `position/rope_delta`，不替换 cache 或 layer arrays。Chapter 45 frozen HF `DynamicCache` fixture、LifeAI dynamic 与 static 三路的全四层有效 K/V、hidden/logits、`8→9→10` timeline 和 greedy `[8,8,8]` 一致；capacity 满、reset/reuse、固定 bytes 与错误原子性均有默认离线门禁。真实 RTX 4090 D Float32 capacity-128 验收进一步证明 56 个 K/V buffers 的 object/pointer identity、nonalias 与 reset，四阶段 static/dynamic prefix/logits bitwise；32-token GPU allocated bytes 从 `4,270,103,300` 降到 `3,645,283,076`。后者仍约 `3.65 GB`，所以该章只关闭 K/V `cat` 和历史 prefix copy，不声称 attention/linear/MLP/logits workspace 零分配或整图静态编译。Episode 10 保持 Open。Chapter 47 的 BF16 长生成停在 step 79 的跨 dtype greedy 边界，Float32 CUDA 与 HF argmax 一致，workspace reuse 还没有数据；单图、batch 1、全一 mask、greedy 边界仍未扩张。

[`Chapter 45 — Qwen3-VL dynamic KV decode 与 image-to-text generation`](episodes/episode09_qwen3_vl_multimodal_perception/chapter45_qwen3_vl_dynamic_decode.md) 已于 2026-08-21 Closed，并关闭 [`Episode 09 — Qwen3-VL 多模态感知`](episodes/episode09_qwen3_vl_multimodal_perception/README.md)。每层 K/V 以 `(head_dim, kv_heads, tokens, batch)` 保存 QK-Norm+mRoPE 后的 K 与原始 V，不持久化 GQA repeat；物理 cache 长度与 request-local `rope_delta` 被拆成两个状态。tiny oracle 的 cache 长度为 `8→9→10`，全四层 K/V、hidden、logits 与 greedy `[8,8,8]` 对齐。官方 2B Float32 reference tensor/metadata SHA256 为 `a98812e…3e81` / `569fe366…cfc`；RTX 4090 D 上 prefill/decode0/1/2 logits max-abs 为 `3.8624e-5 / 4.0054e-5 / 2.9564e-5 / 2.9087e-5`，四步 argmax 全同，生成 one-based ids `[1987,2169,375,265]` 与文本 `This image is a`。其遗留的 static/bounded K/V 已由 Chapter 46 关闭；whole-loop workspace reuse、更长 generation、video、multi-image、batch/padding 和 sampling 仍未覆盖。

[`Chapter 44 — Qwen3-VL processor/chat 与 mRoPE decoder prefill`](episodes/episode09_qwen3_vl_multimodal_perception/chapter44_qwen3_vl_multimodal_prefill.md) 已于 2026-08-21 Closed。它在 Chapter 43 的 vision 基础上补齐 raw PNG/JPEG/RGB decode、torchvision-compatible CPU UInt8 bicubic、content-list chat、placeholder expansion、T/H/W mRoPE、main visual replacement、三层 DeepStack injection 与完整 28-layer decoder prefill。ModelScope revision `ae9985b…9c53` / Hugging Face revision `78448d…becd` 继续绑定同一官方资产；Float32/BF16 reference SHA256 为 `d7d3b58c…b60f5` / `711749d9…cb5ae`。RTX 4090 D 两次 80-stage gate 全部通过：sequence `76`、image tokens `64`、raw max-abs `0`；Float32 final/logits max-abs `0.00094986 / 0.00083363`、combined warm `0.703 s`，BF16 为 `6.9375 / 7.4375`、`0.751 s`，后者只作为跨后端边界。

[`Chapter 43 — Qwen3-VL 2B vision architecture 与真实权重 parity`](episodes/episode09_qwen3_vl_multimodal_perception/chapter43_qwen3_vl_vision_architecture.md) 已于 2026-08-21 Closed，同时开启 [`Episode 09 — Qwen3-VL 多模态感知`](episodes/episode09_qwen3_vl_multimodal_perception/README.md)。ModelScope revision `ae9985b…9c53` 与 Hugging Face revision `78448d…becd` 被分别冻结；4.255 GB 单文件包含 625 个 BF16 tensor、`2,127,532,032` 参数和 `4,255,064,064` payload bytes。预处理后 patch/grid、per-temporal-frame 24-layer vision tower、未 merge 的 `patch_hidden_state`、三份 merge 后 DeepStack 与供 decoder 消费的 `visual_embeddings` 已实现。RTX 4090 D Float32 strict `visual_embeddings` max/mean/relative L2/cosine 为 `6.771088e-5 / 2.2492045e-6 / 5.461097e-6 / 1.0`，warm forward `0.024733474 s`；BF16 的 `0.890625 / 0.02120505 / 0.05465893 / 0.9985048` 与 warm `0.056884242 s` 只记作跨后端边界。

[`Chapter 42 — 显式环境事件记忆写回与因果验收`](episodes/episode08_environment_action_loop/chapter42_environment_event_memory.md) 已于 2026-08-21 Closed。ModelScope Qwen3-8B 在 RTX 4090 D 上完成 8 个 full-feedback writer，全部 clean success 且与 BFS 合计同为 44 步；8 次显式 policy append 后 fresh-load journal 恰有 8 条。CPU Qwen3-Embedding raw top-1 / 生产 exact-spec context 均为 `8/8`，相关/干扰 prompt `8/8` 等 token，mirrored route `8/8` non-solving。三个 `feedback=:none` reader 臂为 no-memory `0/8`、retrieved `7/8`、matched-distractor `0/8`，相关记忆相对两组对照的双侧精确 McNemar p 均为 `0.015625`；`grid/08` 是正确检索后的 reader 执行失败。独立 replay 不加载 generation/embedding、不 append，重放 32 rows、304 prompts、273 tool outcomes、272 transitions，并重算 8 组 event/source/prefix evidence。环境事件记忆条目已关闭；Episode 08 保持 Open，跨 adapter timeout、execution failure、e-stop 和 idempotent action safety 仍是具身线的下一缺口。

[`Chapter 41 — Qwen3 MoE grouped scattered expert-cache dispatch`](episodes/episode06_qwen3_moe_and_model_expansion/chapter41_qwen3_moe_grouped_scattered.md) 已于 2026-08-21 Closed，并关闭 [`Episode 06 — Qwen3 MoE 与模型架构扩展`](episodes/episode06_qwen3_moe_and_model_expansion/README.md)。新 pointer-backed `m32n8k16` / `m16n16k16` kernels 直接读取 generation-safe expert pointer tables；官方 30B 同进程 2-token 与 32-token 三路对照中，两条 grouped 路径的 prefill/decode logits、逐层 routes、每次 expert I/O 与 cache traffic 全部 exact。grouped-scattered 分别消除 `10.560 / 16.930 GB` logical active concat，请求从 `5.324 / 18.155 s` 降到 `0.495 / 2.975 s`；HF argmax 保持一致。该章选择的下一架构 Qwen3-VL 已由 Chapter 43 启动并关闭 vision-only 第一阶段。

[`Chapter 40 — 确定性 GridWorld observation/action 与真实反馈闭环`](episodes/episode08_environment_action_loop/chapter40_deterministic_gridworld.md) 已于 2026-08-16 Closed，同时开启 [`Episode 08 — 环境与行动闭环`](episodes/episode08_environment_action_loop/README.md)。本章加入与模型无关的 observation/action/transition/environment 类型、hidden-wall GridWorld、唯一 allowlisted `move(direction)` 副作用面、动作预算、环境终态评分与联合 model/environment replay。冻结 8 题上 BFS oracle 和 Qwen3-4B full-feedback 均为 `8/8`、44 个动作、0 个非法动作，逐题都是最短路；首轮 prompt `8/8` 完全相同的 feedback-withheld 臂为 `0/8`、67 个非法/失败动作，配对 McNemar p=`0.0078125`。第二进程重算 148 / 148 prompts、140 / 140 tool outcomes、132 / 132 transitions 和 16 / 16 final states。环境事件记忆写回已由 Chapter 42 完成；Episode 08 只剩跨 adapter safety semantics，因此保持 Open。

[`Chapter 39 — 跨请求、可回放的语义记忆闭环`](episodes/episode07_agent_closed_loop/chapter39_persistent_semantic_memory.md) 已于 2026-08-16 Closed，同时关闭 [`Episode 07 — 智能体闭环`](episodes/episode07_agent_closed_loop/README.md)。版本化 append-only JSONL source journal、fresh-load 严格恢复、启动时 exact embedding index 重建、retrieval context 注入与 trace digest 均已接入真实模型。冻结 12 个 synthetic private-fact tasks 上，Qwen3-Embedding-0.6B top-1 / recall@1 均为 `12/12`；Qwen3-4B 的 no-memory / retrieved / token-matched distractor 为 `0/12 / 12/12 / 0/12`，两组精确 McNemar p 均为 `0.00048828125`。第二进程从同一 journal 重建的 context digest、完整 prompt digest 和 token 数为 `36/36` 一致。默认专项 `100 / 100`；真实 tokenizer 合计 `112 / 112`。

[`Chapter 38 — 工具到底帮不帮得上忙`](episodes/episode07_agent_closed_loop/chapter38_qwen3_tool_task_success.md) 已于 2026-08-16 Closed。Chapter 36 测「协议是否合法」、Chapter 37 测「单轮是否答对」，本章补上两章都留着的缺口：**工具闭环本身的任务成功率**。利用 Chapter 37 已冻结的无工具基线（Qwen3-4B 在 150 道 GSM8K 上 `141/150 = .940`），在**逐字节相同的用户消息**上做三臂配对对照：`tool-declared` 与 `tool-nudged` 都是 `137/150 = .913`，精确 McNemar p 分别为 `0.2891` / `0.3877`。

本章最重要的发现不是那 `2.67` 个点，而是**它不是工具造成的**：`tool-declared` 掉的 6 题里调用过工具的是 `0` 题，`tool-nudged` 掉的 8 题里只有 `1` 题；工具在被真正使用时基本中性（用工具的 28 题 `26/28`，同批题基线 `27/28`）。也就是说往 prompt 里加约 200 token 的 `# Tools` 头，在完全不触发工具的题上也会翻掉 4%–8% 的题。另一条：两个工具臂准确率完全相同（`137` vs `137`），却有 `8/150` 题在两个方向上互换——只看准确率会误判为「两臂等价」。工具调用的失败模式也很具体：`31` 次调用中 `3` 次失败全部集中在同一题，模型反复把**代数方程**丢给只会求值的计算器，连续三轮只换变量名重试。

[`Chapter 37 — Qwen3 dense 任务质量基线`](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality.md) 已于 2026-08-16 Closed。这是项目第一次回答「复现出来的模型答对率是多少」，而不是「和 HuggingFace 一不一样」。冻结 MMLU 200 题（8 subject × 25，含许可与上游 row_idx provenance）与 GSM8K 150 题，跑 loglikelihood 与 generative 两种口径：0.6B/1.7B/4B 的 MMLU loglikelihood 为 `.365 / .395 / .555`，generative 全集为 `.295 / .305 / .530`，4B 的 GSM8K 为 `141/150 = .940`。

本章最重要的是两条负结果。其一，**MMLU loglikelihood 的逐题决策在 BF16 下不可复现**——既不跨 dtype，也不跨设备，甚至不跨同一实现里两条数学等价的写法：与 HuggingFace fp32 参照在协议对齐后一致率为 `193/200 = 96.5%`（协议不对齐的 fast 捷径是 `189/200`，其中约一半分歧其实来自捷径而非 dtype）；同一份权重同一协议，CUDA 给 `73`、CPU 给 `74`、fp32 给 `70`；我们自己 fast 与 general 两条路径在同一块 GPU 上也有 `6/200` 翻转，翻转题的 margin 全是 `0.125` 的整数倍，与 BF16 表示间距一致。其二，**generative 口径的数字被我们自己的 token 预算压低**：三个模型中每一个未解析的题都是被截断的题（`14/14`、`52/52`、`23/23`），因此全集数是下界、未截断子集是有偏上界，两个数必须一起报。另需记住位置偏置存在且各模型方向不同（0.6B 偏 A `128/24/24/24`、1.7B 偏 B `45/79/48/28`、4B 轻微偏 C），「永远选 A」在本题集上就有 `.270`，0.6B 的 `.365` 只高出 9.5 个点。

[`Chapter 36 — Qwen3 tools chat template HF parity 与 4B 工具调用闭环`](episodes/episode07_agent_closed_loop/chapter36_qwen3_tools_chat_template.md) 已于 2026-08-16 Closed，同时开启 [`Episode 07 — 智能体闭环`](episodes/episode07_agent_closed_loop/README.md)。本章第一次把参照物从「LifeAI 与 HF 的数值一致」换成**外部独立实现**：官方 Jinja 模板经 CPython + jinja2（不需要 torch/transformers）渲染的结果。30 / 30 case 逐字节相同，真实 Qwen3-4B tokenizer 下 token id 亦逐位相同。过程中修复了 Chapter 08 遗留的两条真实分歧——历史 assistant 的 `<think>` 块未按官方语义剥离、以及无 user 消息时 `last_query_index` 方向相反；前者会在 `--thinking` 多轮聊天的第 2 轮起真实发生。`tools` / `tool` 角色 / `tool_calls` 以官方模板 sha256 fail closed，`tojson` 按 CPython `json.dumps(ensure_ascii=False)` 复刻，含 CPython `repr(float)` 与任意精度整数。fixture 与 Close 前的对抗式复核共抓到四个真实 bug，其中最重要的一条是 `JSON3.read` 会把 `1.0` 窄化成 `Int64`，使原本的浮点 fail-closed 保护完全触发不到、静默渲染出与 HF 不同的 prompt；已改为用保留数字词法的 `parse_qwen3_json`，并拒绝 `JSON3.Object`。

[`Chapter 35 — Qwen3 MoE bounded host projection-buffer reuse`](episodes/episode06_qwen3_moe_and_model_expansion/chapter35_qwen3_moe_host_buffer_reuse.md) 已于 2026-08-12 Closed。in-place safetensors decode 与 8-slot/72 MiB final host matrix pool 只在 CUDA pageable ownership 明确安全时启用；CPU identity 和 pinned async 自动无池，上传失败也会完整归还 reader task leases。真实 30B-A3B English32 同进程 A/B 中 cold/revisit allocation 从 `28.967 GB` 降到约 `0.288 GB`（`99.01%`），latency 从 `13.770 / 11.358 s` 降到 `10.471 / 8.763 s`（`1.315× / 1.296×`），3,039 borrow/return 完整配对且所有输出 exact。

[`Chapter 34 — Qwen3 MoE bounded safetensors read-buffer reuse`](episodes/episode06_qwen3_moe_and_model_expansion/chapter34_qwen3_moe_read_buffer_reuse.md) 已于 2026-08-12 Closed。cache-backed tensor reads 现在默认按 reader worker 预分配有界 raw pool：真实 8-worker 只常驻 `25,165,824` bytes，3,039 misses 恰好借用 3,039 次。30B-A3B English32 同进程交错 A/B 中 cold/revisit allocation 从 `57.647 GB` 降到 `28.967 GB`（`49.75%`），消失的约 `28.680 GB` 与 logical raw payload 对齐；latency 从 `17.079 / 15.576 s` 降到 `14.052 / 11.653 s`（`1.215× / 1.337×`）。所有输出 exact；最终 host matrices 未复用，pinned H2D ownership 不变。

[`Chapter 33 — Qwen3 MoE safetensors decode copy elision`](episodes/episode06_qwen3_moe_and_model_expansion/chapter33_qwen3_moe_decode_copy_elision.md) 已于 2026-08-12 Closed。多维 BF16/F32 同 dtype safetensors decode 不再先复制线性数组再 `permutedims`；最终矩阵仍拥有独立存储，零维/一维仍显式 copy。真实 30B-A3B English32 cold/revisit allocation 从 `86.326 GB` 降到 `57.646 GB`（`33.22%`），消失的约 `28.680 GB` 与 logical BF16 payload 对齐；所有输出 exact。相邻实验 cold 为 `16.540 vs 17.122 s`、revisit 为 `14.882 vs 14.589 s`，因非同进程交错 A/B 而不声称通用 latency speedup。

[`Chapter 32 — Qwen3 MoE adjacent safetensors read experiment`](episodes/episode06_qwen3_moe_and_model_expansion/chapter32_qwen3_moe_coalesced_reads.md) 已于 2026-08-12 Closed。真实 checkpoint 的每个 expert 均以严格相邻的 `down → gate → up` 存放；coalesced 模式把 English32 cold/revisit 的 read syscall 从 `9,413 / 9,368` 降到 `3,304 / 3,298`（约 `64.8%`），但 request median 从 `17.122 / 14.589 s` 恶化到 `21.221 / 19.488 s`。shared-open 为 `17.147 / 14.586 s`，与原路径无可归因差异。三种模式所有输出 exact；默认保持 `expert_read_mode=:tensor`，避免合并大 read 破坏 8-worker 的 I/O 与 BF16 decode/transpose overlap。

[`Chapter 31 — Qwen3 MoE storage-aware read-worker sweep`](episodes/episode06_qwen3_moe_and_model_expansion/chapter31_qwen3_moe_read_worker_sweep.md) 已于 2026-08-12 Closed。固定 32-token English + greedy decode、4 GiB layer-balanced cache 与 scattered dispatch，每轮 cold 前对 61 GB checkpoint 执行 `POSIX_FADV_DONTNEED`，并以 `/proc/self/io` 证明实际 storage reads 约 `26.236 GB`；紧随 revisit 为零 storage bytes。1/2/4/8-worker cold 中位 `48.181 / 30.614 / 20.737 / 16.962 s`，revisit 为 `37.349 / 23.316 / 17.015 / 14.553 s`，8-worker 分别加速 `2.840× / 2.566×`，全部输出 exact。overlap 保持 opt-in，但未显式配置时 worker 改为 `min(8, Threads.nthreads())`。

[`Chapter 30 — Qwen3 MoE bounded async miss pipeline`](episodes/episode06_qwen3_moe_and_model_expansion/chapter30_qwen3_moe_async_miss_pipeline.md) 已于 2026-08-12 Closed。router 完成后，当前层 cache misses 可由 bounded Julia tasks 并行读取，再按确定 active-expert 顺序上传/写入 cache；entry generation、LRU 和容量语义不变。CUDA 另有按 worker window 有界、显式同步/解绑的 pinned transfer stream。真实 30B-A3B 4-thread warm-page-cache 实验中，pageable overlap 把请求中位从 `10.677 s` 降到 `5.423 s`（`1.969×`），全部 logits exact；pinned 为 `5.481 s`，没有额外收益，因此推荐显式 4-worker pageable overlap，默认仍保持 sequential。

[`Chapter 29 — Qwen3 MoE scattered dispatch state reuse`](episodes/episode06_qwen3_moe_and_model_expansion/chapter29_qwen3_moe_scattered_reuse.md) 已于 2026-08-12 Closed。CUDA session 现在按 ordered expert ids + 单调 entry generations 匹配 pointer plan，避免 allocator 地址重用造成 stale plan；每层最多保留 4 plans，全 session 最多保留 4 个 route-shape workspaces，cache clear/reconfigure 会同步失效。真实 30B-A3B hit 的 96 次调用均零 pointer build/upload、零 workspace allocation，只保留 `26,832 + 294,912` bytes 状态。`gc=8` 连续 100 次 exact/零 I/O 且 free checkpoints 不下降；`gc=0` 连续 500 次没有 live leak，reclaim 后完全恢复，但运行中 allocator pool 仍扩张 `885.9 MB`，p95/max 为 `283 / 758 ms`，所以长期建议仍为每 8 层 GC。

[`Chapter 28 — Qwen3 MoE scattered expert cache dispatch`](episodes/episode06_qwen3_moe_and_model_expansion/chapter28_qwen3_moe_scattered_cache.md) 已于 2026-08-12 Closed。旧 cache hit 虽为零 expert read/upload，仍在 48 层 prefill + 48 层 decode 中 materialize 96 次 active tensors，共 `10.551 GB` D2D copy，并每层强制 GC。新 CUDA indexed/bucketed kernels 只上传 `26,832` bytes device pointer tables，直接读取缓存持有的 BF16 matrices；`scattered + gc8` 的 hit prefill/decode/request 为 `0.078 / 0.073 / 0.151 s`，相对 materialized request 加速 `82.89×`，所有 logits exact 且 Transformers reference argmax 一致。`gc=0` 的 100 次重复虽有 `0.109 s` 中位数，却损失 `0.9375 GiB` allocator free 并出现 `0.729 s` 尾延迟，因此冻结推荐为每 8 层 GC；pointer/workspace reuse 与异步 miss path 后续由 Chapter 29–31 完成，grouped scattered 已由 Chapter 41 闭环。

[`Chapter 27 — Qwen3 MoE layer-balanced expert cache`](episodes/episode06_qwen3_moe_and_model_expansion/chapter27_qwen3_moe_layer_balanced_cache.md) 已于 2026-08-12 Closed。全局 LRU 在 48 层顺序扫描且工作集大于缓存时会 thrash：真实 30B `English32 → Chinese32 → English32` trace 即使给 8 GiB 也只有 `4.73%` 命中。按层公平保留 9/14/18 slots 的 4/6/8 GiB 配置将命中率提升到 `12.07% / 17.81% / 22.56%`，I/O 单调降到 `76.29 / 71.32 / 67.19 GB`。同 8 GiB 对照少读 `18.71%`、加速 `1.082×`；但 4 GiB 只比 8 GiB 慢 `1.48%`，最终保留 `7.44 GB` vs `1.88 GB` GPU free，因此成为该冻结 trace 的建议。所有 English replay logits/token exact；当时的 device concat/GC 与同步 miss path 已由 Chapter 28–31 继续优化。

[`Chapter 26 — Qwen3 MoE active-expert device cache`](episodes/episode06_qwen3_moe_and_model_expansion/chapter26_qwen3_moe_expert_cache.md) 已于 2026-08-12 Closed。`HFQwen3MoEOffloadSession` 新增默认关闭、按实际 tensor bytes 预算的 device LRU，key 为 one-based layer/expert；request reset 保留缓存，显式 clear 撤销缓存 tensor 的逻辑所有权。真实 30B-A3B 8 GiB case 容纳 892 entries、`8.418 GB`，零淘汰且最终仍有 `4.346 GB` GPU free。重复请求 prefill 734 次、decode 384 次全部命中，expert read/upload 从 `8.418 GB` 降到零；prefill/decode/request 相对 warm fill 加速 `1.775× / 1.533× / 1.722×`，fill/hit exact 且 Transformers BF16 reference argmax 一致。该章的零淘汰结论只适用于冻结短请求；长自然文本容量与 scan thrashing 已在 Chapter 27 单独量化，pinned-memory 与异步预取仍未完成。

[`Chapter 25 — Qwen3-30B-A3B GPU resident/offload session`](episodes/episode06_qwen3_moe_and_model_expansion/chapter25_qwen3_moe_gpu_offload.md) 已于 2026-08-12 Closed。真实官方 30B-A3B 现在以 attention/router/norm/LM head 常驻、active experts 逐层从 safetensors 上传的方式在 RTX 4090 D 运行；40,960-token BF16 static KV `3.75 GiB` 已实际分配，常驻参数 `2.291 GiB`，加最坏单层 experts 的工作集硬下限为 `7.166 GiB`。2-token prompt/decode 与 Transformers BF16 reference argmax 均一致；32-token grouped steady 为 `23.82 / 4.63 s`，相对 scalar production `26.02 / 6.18 s` 为 `1.092× / 1.335×`。小 2-token case 的 grouped 只有 `0.938× / 0.899×`，因此宽 prefill 才启用 WMMA。完整 40K window 填充和长序列质量仍未声称完成。

[`Chapter 24 — Qwen3 MoE 架构支持`](episodes/episode06_qwen3_moe_and_model_expansion/chapter24_qwen3_moe_architecture.md) 已于 2026-08-12 Closed。CPU Float32 correctness、Transformers tiny/官方 30B parity、Float32/native BF16 active-expert streaming、官方 30B-A3B immutable 资产契约、compact Reactant/XLA CPU 与 RTX 4090 D CUDA indexed/bucketed dispatch 已完成。官方 61 GB checkpoint 的 16 分片 SHA256 全部通过；Float32 的 `1,152 / 1,152` 路由槽位一致，prompt/decode logits max-abs `4.39e-5 / 1.53e-5`；native BF16 路由槽位重合 `95.92%`，两组 logits max-abs `0.3125`，两种口径 argmax 全一致。BF16/Float32 streamer 峰值 RSS `3.50 / 4.62 GiB`。该章关闭时默认全套 `5,948 / 5,948`，XLA `3 / 3`、CUDA `38 / 38`；当时留下的 40K GPU session 已由 Chapter 25–28 继续完成。

[`Chapter 23 — Qwen3 XLA 设备端采样`](episodes/episode05_deployment_memory_and_sampling/chapter23_qwen3_xla_device_sampling.md) 已于 2026-08-01 Closed。temperature / top-k / top-p / inverse-CDF 采样策略整体进入编译好的 prefill/decode executable：宿主每 token 只送一个 4 字节 uniform、取回一个整数，不再传回 151,936 维 logits。策略用 `top_k` 次 masked reduction 提取候选（不排序），nucleus 改写为「严格排在候选之前的质量 < top_p」，inverse-CDF 仍按词表 index 顺序走。真实 Qwen3-0.6B 在本机 RTX 5080 CUDA XLA 上以同一串 uniform replay，与宿主策略 **38/38 token 完全一致**，decode 从 `23.66` 提升到 `237.23` tok/s（`10.03×`），已贴近 greedy 的 246 tok/s。`top_k` 是编译期常量，temperature/top_p 是运行期设备标量。

[`Chapter 22 — Qwen3-Embedding-0.6B 与最小语义记忆`](episodes/episode05_deployment_memory_and_sampling/chapter22_qwen3_embedding_memory.md) 已于 2026-07-31 Closed。独立的 151,669-vocabulary / 32K embedding contract、官方尾 `<|endoftext|>` post-processor、base-model safetensors namespace、变长批 mask、last-token pooling、五档 MRL 和 dense exact cosine memory 已完成；真实 CPU 与 RTX 4090 D CUDA BF16 的 token/mask、15 组 top-k 全一致，embedding/similarity max-abs 均低于 0.01。

[`Chapter 19 — Qwen3-8B / RTX 4090 D 日常本地部署`](episodes/episode05_deployment_memory_and_sampling/chapter19_qwen3_8b_4090d_deployment.md) 已于 2026-07-30 Closed。本阶段明确区分容量上限与日常选择：14B mixed RTN 是同卡已实证生成上限，但仅 0.377 tok/s 且上下文余量很小；日常部署选择无量化误差的 8B BF16，冻结为 4K 总 context、3,584-token prompt/history、512-token output、64-token 分块 prefill。CUDA eager 路径的 3,584 prefill 为 46.85 s，3,584+512 整窗 decode 为 10.25 tok/s，保留 sampling 与多轮历史裁剪能力。

[`Chapter 18 — Qwen3 Activation-Aware INT4 校准`](episodes/episode04_efficient_inference_and_quantization/chapter18_qwen3_activation_calibration.md) 已于 2026-07-29 Closed。独立的 8×32 calibration token、native BF16 CPU/GPU 逐层 activation second-moment 采集、`:activation_mse` scale search 与 streamed/in-memory 一致性均已完成。RTX 4090 D 上同 12.093 GiB mixed layout 的真实结果为 4/16、首次分歧第 5 token，没有守住 Chapter 17 mixed RTN 16/16；该 diagonal 近似不称为完整 AWQ/GPTQ。

[`Chapter 17 — Qwen3 Reconstruction-Calibrated INT4 与预算化混合精度`](episodes/episode04_efficient_inference_and_quantization/chapter17_qwen3_calibrated_int4.md) 已于 2026-07-29 Closed。per-row/group MSE clipping search、按层/投影/LM head 覆盖的 INT4/INT8/BF16 计划，以及真实参数树/Qwen3 topology 的逐 byte 预算均已完成。RTX 4090 D 实测：14B 全 INT8（tree 14.487 GiB）和 12.093 GiB mixed RTN 均与 BF16 reference 16/16 greedy 一致；同布局 mixed MSE 虽降低 full-logits max/mean error，却只有 4/16，证明 reconstruction error 不能作为生成 fidelity 代理。

[`Chapter 16 — Qwen3 XLA BF16 Compiled Decode 与 INT8/INT4 量化`](episodes/episode04_efficient_inference_and_quantization/chapter16_qwen3_xla_decode_quant.md) 已于 2026-07-26 Closed。XLA BF16 static-cache decode 编译完成：设备端 greedy 闭环 steady **246 tok/s**（eager 的 16.1 倍），16 步 greedy 与 HF BF16 全对。RTN 量化让 8B（INT8，8.22 GiB）与 14B（INT4，8.38 GiB）首次驻留 16.3 GiB GPU：8B token 级行为近乎无损（greedy 14/16，仅近平局翻转），14B INT4 一致率 4/16 如实冻结——无校准 INT4 的生成保真是明确的下一个边界。

[`Chapter 15 — Qwen3 BF16 CUDA / XLA Accelerated Inference`](episodes/episode04_efficient_inference_and_quantization/chapter15_qwen3_bf16_accel.md) 已于 2026-07-26 Closed。设备通用向量化 BF16 路径（CPU 上与 Chapter 14 循环路径逐位相同）在 RTX 5080 上以原生 BF16 张量核运行：0.6B/1.7B/4B CUDA parity 与 16 步 greedy 全部与 HF BF16 一致，吞吐 15.3/14.1/8.1 tok/s（CPU 的 33—92 倍），VRAM ≤ 12.1 GiB；Reactant XLA BF16 编译 prefill 通过（编译 44.8 s、steady 1.36 ms）。推理验证主战场从 CPU 移至 CUDA/XLA；8B GPU 驻留超出 16.3 GiB VRAM 保持边界。

[`Chapter 14 — Qwen3 Native BF16 Mixed-Precision Compute`](episodes/episode04_efficient_inference_and_quantization/chapter14_qwen3_bf16_compute.md) 已于 2026-07-26 Closed。独立 BF16 推理路径逐算子镜像 Transformers 4.51.0 混合精度语义；0.6B/1.7B/4B/8B 与 HF BF16 逐层对齐、argmax 零失配、16 步 greedy token 序列完全一致；参数常驻内存减半，8B 完成本机首个 >4B 全量驻留 greedy 生成（峰值 RSS 19.0 GiB）。既有 F32 / 流式 / XLA 路径零改动。

[`Chapter 13 — Qwen3 Streamed Loading and 8B/14B/32B Real-Weight Parity`](episodes/episode03_model_family_and_large_weights/chapter13_qwen3_streamed_large_weights.md) 已于 2026-07-25 Closed。流式 / 逐层 safetensors 加载（与 in-memory 路径逐位一致）让 8B / 14B / 32B 在峰值 ≤ 8.9 GiB 内完成真实权重逐层 parity，untied LM head 获得真实证据；Qwen3 dense family 六尺寸的真实权重验证闭环就此完成。

[`Chapter 12 — Qwen3 Dense Family Real-Weight Parity`](episodes/episode03_model_family_and_large_weights/chapter12_qwen3_dense_real_weights.md) 已于 2026-07-25 Closed。1.7B 与 4B 真实权重经分片 safetensors index 加载并在显式容差内完成逐层 hidden/logits/dynamic/static decode parity，loader 零改动一次通过；tied embedding 的三个官方尺寸（0.6B/1.7B/4B）全部实跑。8B/14B/32B 因 Float32 全量加载需 30.5—122.1 GiB、超出本机 30 GiB RAM，保持显式未验证边界。

## 已实现能力

### 1. 模型基本组件

- scaled dot-product attention：同时保留手写版本与基于 `NNlib.batched_mul` 的批量版本（均支持 GQA/MQA 分组），便于原理对照和正确性验证。
- Multi-Head Attention：包括 Q/K/V/O 投影、head reshape / merge 和 causal mask；`head_dim` 可独立于 `d_model` 配置，`use_bias` 可关闭。
- GQA / MQA：`num_kv_heads` 独立可配，K/V 投影与 KV cache 按 KV head 数缩减；manual reference、无物化分组实现与 `repeat_kv` 展开三路等价性已测试钉死。
- QK-Norm（Qwen3 语义）：per-head RMSNorm、独立 q/k scale、位于 head reshape 之后 RoPE 之前，独立开关，关闭时参数树与 legacy 完全一致。
- RoPE：支持预计算 cos / sin cache、可配置 `rope_theta` 和增量解码所需的绝对起始位置；同时支持 legacy `:interleaved` 与 HF Qwen3 `:rotate_half` 配对。
- learned absolute position：full、dynamic/static KV cache 与 XLA decode 共用显式绝对位置；位置表上限 fail closed。
- TransformerBlock：采用 pre-norm、attention residual 和 MLP residual，可独立选择 LayerNorm / RMSNorm 与 GELU / GELU-New / SwiGLU / Qwen3 sparse MoE。
- GPTModel：包括 token/可选 position embedding、多层 TransformerBlock、final norm 和 LM head；支持 embedding / LM head 单 kernel 权重共享，并可分离 projection bias 与 LM-head bias。
- legacy 默认仍为 LayerNorm + GELU + untied；modern 配置可通过独立开关组合，不改变旧调用。
- HuggingFace Qwen3 dense 导入：冻结 0.6B / 1.7B / 4B / 8B / 14B / 32B 六个官方规格与 config checksum，可自动识别或显式要求 variant；严格解析 config，读取 BF16/F32 safetensors 单文件或 index 分片，完整映射 embedding、attention、QK-Norm、MLP、final norm 与 tied/untied LM head；missing、unexpected、duplicate、shape/dtype/config 错误均 fail closed。六个真实 checkpoint 全部实跑逐层 parity：0.6B—4B 全量加载，8B—32B 流式加载。
- Qwen3 MoE 导入（Chapter 24–35、41，Closed）：Float32 top-k routing、逐 expert SwiGLU、all-sparse decoder topology、原始 `mlp.experts.N.*` 权重名映射和 full/dynamic/static cache 已完成 Transformers tiny/官方 30B parity。`stream_hf_qwen3_moe_forward` 以 header-only index 在路由后只读取 active experts，可选择 Float32/native BF16；官方 immutable revision、30.53B 参数、config/index 与 16 分片 checksum 已形成代码级资产契约。Reactant/XLA CPU 使用 compact route-major fallback；RTX 4090 D 具备 indexed/bucketed/grouped WMMA，并由 `HFQwen3MoEOffloadSession` 将真实 streamer、全容量 static KV 和 global/layer-balanced device LRU 接成可运行的 30B session。scalar 与 grouped CUDA cache 都可用 device pointer tables 直接读取分散 BF16 expert matrices，有界复用 generation-safe pointer/workspace state，并独立配置 forced-GC cadence；当前层 post-router misses 可用 storage-verified bounded parallel reads/pinned upload pipeline。batch reader 可严格合并相邻 safetensors ranges，但实测默认仍应逐 tensor 读取；同 dtype decode copy、raw payload allocation 与 CUDA pageable final host-matrix allocation 已依次消除。
- Qwen3-VL-2B-Instruct vision 导入（Chapter 43）：分别冻结 ModelScope/Hugging Face immutable revision 与 13-file checksum；strict nested config 和 tensor oracle 精确覆盖 625 个 BF16 tensor、`2,127,532,032` 参数。预处理后 image grid/token count/patchify、3D patch projection、learned position interpolation、H/W vision RoPE、24-layer per-temporal-frame packed attention、block `5/11/17` DeepStack mergers 与 main merger 已实现。公开输出区分未 merge 的 `patch_hidden_state`、main merger 后供 decoder 消费的 `visual_embeddings` 和三份 merge 后 DeepStack features。vision-only loader 只读取 `406,957,056` 个 `model.visual.*` 参数，可选择 Float32/BFloat16 和 CPU/CUDA target；RTX 4090 D Float32 已完成 Transformers 4.57.0 逐 stage strict parity。
- Qwen3-VL raw processor/chat、decoder prefill 与 dynamic/static generation（Chapter 44–46）：raw PNG/JPEG/RGB decode、官方 CPU UInt8 bicubic、normalize/patchify、独立 VL tokenizer profile、content-list chat、placeholder expansion、T/H/W mRoPE 与 `rope_deltas` 已实现。main visual embeddings 在 layer 0 前替换 image-token embedding，三份 DeepStack features 在 decoder layers `0/1/2` 后只加到 visual rows；28-layer GQA/QK-Norm/SwiGLU/tied-head prefill 支持 Float32/BFloat16 CPU/CUDA。请求级 cache 保存未重复 GQA 的 K/V，既可使用 Chapter 45 dynamic correctness baseline，也可按调用方容量预分配固定 backing storage；cached prefill 后只以选中 token 做增量 decode，static state 可在不替换 arrays 的前提下 reset/reuse。高层 API 已闭合 raw single-image greedy generation。确定性 `256×256` image 形成 sequence `76` / image tokens `64`；RTX 4090 D Float32 的 prefill/三步 decode token 与文本 strict gate 全部通过，BF16 static/dynamic decode 只做 same-device bitwise smoke。fixed K/V 不等于整个 decode step 零分配或静态编译。
- Qwen3-Embedding-0.6B 导入（Chapter 22）：独立冻结 HF revision 和 8 个
  asset SHA256，严格区分 151,669 vocabulary、32K model context、
  SentenceTransformers base-model namespace 与 causal-LM contract；
  `load_hf_qwen3_embedding_bundle` 以 BF16 载入 595,776,512 参数，
  hidden-state 前向不投影 vocabulary logits、也不保留 KV cache。
- 流式 safetensors 加载（Chapter 13）：`open_safetensors_reader` header-only 索引 + `read_safetensors_tensor` 按需读取 + `stream_hf_qwen3_forward` 逐层 trace 与 dynamic decode；embedding 按 token 行从磁盘 gather，单层参数映射与 in-memory loader 共用；与全量路径逐位一致（合成 fixture 与真实 0.6B 验证），32B 峰值 RSS 8.9 GiB。
- native BF16 混合精度推理（Chapter 14）：`load_hf_qwen3_model(...; weight_dtype=BFloat16)` 位保真加载（参数内存减半）+ `hf_qwen3_bf16_forward` 独立路径，逐算子镜像 HF 语义（RMSNorm/QK-Norm/softmax F32 归一化、RoPE 表 F32 转 BF16、线性 BF16 存储 + 分块 F32 累加 + BF16 舍入）；BF16 cached decode 与全量前向逐位等价；0.6B—8B 与 HF BF16 argmax 零失配、16 步 greedy 完全一致。
- BF16 CUDA/XLA 加速推理（Chapter 15）：`hf_qwen3_bf16_accel_forward` 设备通用向量化路径（CPU 上与循环路径逐位相同），CUDA eager 用原生 BF16 张量核（CUBLAS/batched_mul，F32 累加），Reactant XLA 可编译同一实现；0.6B—4B GPU parity/greedy 全对，吞吐 8—15 tok/s；CPU batched matmul 显式分派为 F32 累加防止通用 fallback 破坏契约。
- XLA 设备端采样（Chapter 23）：`_device_sample_next_index` 只用 reduction、
  elementwise select 与标量算术表达 temperature/top-k/top-p/inverse-CDF，
  同一份实现既是宿主参考也被 trace 进 executable；`:device_sample` session
  策略把 `top_k` 固化为编译常量、temperature/top_p 作为运行期设备标量，
  `sample_uniforms` 支持与宿主策略逐 token 对拍。已知契约差异：宿主/HF
  保留与第 k 名并列的全部 token，设备保留恰好 `top_k` 个（并列取较大
  index，与 HF 稳定排序方向一致）。
- XLA BF16 compiled decode（Chapter 16）：static KV cache 的 traced prefill/decode/greedy（traced position、动态写、有效前缀掩码），设备端 argmax 闭环使宿主每 token 只取回一个整数；0.6B steady 246 tok/s（eager 16.1×），greedy 与 HF 全对。
- Qwen3-8B XLA single residency（Chapter 20）：`load_hf_qwen3_compact_model`
  直接以 BF16 流式读取并按层合并 Q/K/V 与 gate/up，不构造完整 unpacked
  参数树；`load_hf_qwen3_bf16_xla_session` 对最终 291-leaf tree 只调用一次
  `Reactant.to_rarray`。分块 K/V 写入每层各 lower 为一个
  `dynamic_update_slice`，替代 64 次逐 token 写入。
- Qwen3-8B XLA resident HTTP service（Chapter 21）：
  `Qwen3XLAHTTPService` 只调用一次 loader，默认仅监听 loopback；
  `/healthz` 与严格 `/api/generate` 支持 buffered/NDJSON、UTF-8 安全
  streaming、1 MiB body/context/options 门禁和 generation single-flight。
  日常 client 只加载 tokenizer，8B 参数与 executable 常驻 server。
- RTN 权重量化（Chapter 16）：INT8 per-channel / INT4 group 打包 + 混合精度选项；`load_hf_qwen3_quantized` 逐投影流式量化加载；分块反量化线性层；8B INT8 与 14B INT4 首次 GPU 驻留（各约 8.2/8.4 GiB），量化只改权重驻留格式不改计算契约。
- 校准与预算化量化计划（Chapter 17）：`LinearQuantizationSpec` /
  `QuantizationPlan` 统一流式与 in-memory 量化，支持 default、projection、
  one-based layer 和独立 LM-head override；INT4 可选确定性
  reconstruction-MSE clipping，`quantized_parameter_bytes` 与
  `estimate_qwen3_quantized_bytes` 对真实树/静态 topology 逐 byte 对齐。
  14B 实测同时冻结正负证据：全 INT8 和 mixed RTN 16/16，mixed MSE 4/16。
- activation-aware INT4（Chapter 18）：`ActivationCalibration` /
  `activation_second_moment` 以 one-based layer/target 绑定输入二阶矩；
  `calibrate_hf_qwen3_activations` 逐层读取权重，支持 CPU 位精确路径和
  无 CUDA 硬依赖的 device callback 加速路径；`:activation_mse` 缺统计、
  错维度、NaN/负值或空统计全部 fail closed。14B 实测 max-logit error
  `3.4238`，但 greedy 仍只有 4/16。
- HuggingFace GPT-2 导入：冻结 revision/checksum，严格映射 learned position、LayerNorm bias、fused QKV 与 HF Conv1D `(in, out)`，验证 causal buffers 与 tied LM head；完整 context 参数量 124,439,808。
- 显式 `hf_token_ids` 处理 HF 0-based 到 LifeAI 1-based 边界；逐层 trace 与 reference 脚本可验证 embedding、每个 block、final hidden、full logits 和 cache decode logits。`Lux.parameterlength` 已包含自定义 Q/K-Norm scale，六个 dense topology 的精确参数量与冻结 reference 一致。

### 2. Tokenizer 与数据

- `AbstractTokenizer` 统一接口：character、byte、byte-BPE、imported HF Qwen3 与 imported HF GPT-2 共用 encode / decode / vocab / special-token / fingerprint API，token id 保持 1-based。
- legacy character `Tokenizer` 完整保留，旧调用与旧 checkpoint 不受影响。
- `ByteTokenizer`：对任意有效 UTF-8 无 OOV、可精确 round-trip；`decode_bytes` 始终可逆，`decode` 提供显式 `:strict` / `:replace` 策略。
- `ByteBPETokenizer`：train-only 确定性训练，固定 tie-break，相同语料与配置产生相同 vocabulary、merge ranks 和 fingerprint。
- `HFQwen3Tokenizer`：严格导入目标 revision 的 NFC、regex、ByteLevel、151,643-token BPE、151,387 merges 与 26 个 added tokens；支持 HF character/Julia UTF-8 byte spans、byte-exact decode、special-token 语义和 1-based 公共 ids。
- Qwen3 embedding tokenizer profile：只接受官方
  `Sequence(ByteLevel, TemplateProcessing)` 的尾 `<|endoftext|>` 模板，
  与 generation profile 分开持久化和 fingerprint；两者不能静默互换。
- `HFGPT2Tokenizer`：严格导入 GPT-2 regex、ByteLevel、50,257-token BPE、50,000 merges 与 `<|endoftext|>`；10 组 ASCII/Unicode/空白/控制字节/special corpus 与 HF 完全一致。
- Qwen3 基础 chat template：支持无 tools 的 system/user/assistant、generation prompt 与 thinking 开关；模板 hash 与三份 tokenizer config checksum 纳入 provenance/fingerprint，未知 revision fail closed。
- Tokenizer artifact v1：显式 schema version、normalization、special tokens、vocabulary / merges 与内容指纹，可独立保存、加载与校验，篡改被拒绝。
- 中文数据管线：以 document 为单位记录来源、许可、checksum、变换配置；确定性文档级无泄漏 split；Tokenizer 只在 train split 上拟合；versioned dataset artifact 与显式 EOS 边界语义。
- 滑动窗口 DatasetLoader 与 DocumentDatasetLoader，支持 batch、stride 和 `drop_last`。
- 稀疏 next-token cross entropy；token-weighted validation loss、perplexity 与 `bits_per_byte` 等 byte-normalized 评估。
- checkpoint format v2：版本化、设备无关，支持全部五类 Tokenizer 的保存恢复，并显式迁移 v1 legacy checkpoint。
- 确定性 checkpoint resume、可配置 global gradient norm clipping、Zygote 常规训练路径与 Reactant + Enzyme 的 XLA 训练路径。

### 3. 生成与推理

- greedy、temperature、top-k 和 top-p sampling；基础生成入口对全部五类 Tokenizer 通用。
- 动态 KV Cache（prompt prefill、单 token decode、cached generation）与固定形状静态 KV Cache（面向编译后增量推理）。
- XLA prefill / decode 接口及编译后生成流程。
- Qwen3-8B XLA 4K batch-1 greedy session：固定 64-token prompt bucket、
  左填充 mask、4,095-slot K/V、设备端 argmax、连续请求 reset 与多轮
  history 裁剪；`scripts/run_qwen3_xla_chat.jl` 是 4090 D 日常入口。
  XLA sampling 尚未作为 Chapter 20 日常 profile 开放。
- full forward、动态 KV Cache、静态 KV Cache 的 correctness matrix 与 microbenchmark。
- CPU、CUDA GPU、XLA CPU、XLA GPU 独立进程 benchmark，可区分 cold compile、warm-up 和 steady-state。
- `load_hf_qwen3_bundle` / `generate_hf_text` 串联本地模型、tokenizer、EOS 与 greedy trace；Qwen3-0.6B 的 full、dynamic、static 生成及 host-tokenizer→XLA static 路径已验证。
- Qwen3 generation config 严格解析、`:sample` / `:config` 与固定 uniform CDF replay 已完成；真实 HF sampled integration 86 / 86 通过，16 步 token/candidate/文本完全一致，概率 global max-abs `5.90086e-6`。
- Qwen3 rotate-half RoPE 已用 Transformers 4.51.0 独立 fixture 验证到 position 40,959；真实 0.6B 的 CPU、CUDA 与 Reactant-XLA GPU cache correctness/benchmark 均有冻结条件和原始 JSON。
- `load_hf_gpt2_bundle` / `generate_hf_text` 串联冻结 GPT-2 模型/tokenizer；embedding、12 blocks、final hidden、full logits 与 full/dynamic/static 8-step greedy text 均通过 Transformers Float32 reference。

### 4. 最小语义记忆

- `embed_texts` 支持 instruction-aware query、left/right padding、right
  truncation、mask-aware last-token pooling，以及
  1024/512/256/128/64 维先截断后 L2 normalization。
- `Qwen3SemanticMemory` / `build_qwen3_semantic_memory` /
  `search_qwen3_semantic_memory` 提供内存内 dense exact cosine top-k；
  文档、embedding 列与 metadata 强校验，稳定按 document index
  处理同分。`examples/qwen3_embedding_memory.jl` 已实跑仓库 notes，
  默认 query 首项稳定返回 Chapter 22。
- Chapter 22 的 dense semantic baseline 本身仍是内存内 exact index；Chapter 39 已增加持久 source
  journal，Chapter 42 再增加 clean environment-event 的显式 policy 写回与 exact-spec retrieval。
  当前仍没有 ANN、reranker、通用摘要/遗忘或并发 writer，因此“已形成可回放链路”不等于“长期
  记忆系统完成”。

### 5. 学习与可视化记录

`notebook/` 已覆盖 Attention 结构、RoPE、prefill / decode、KV Cache 原理与常见错误、动态与静态 cache 等主题；这些 notebook 不只是展示结果，也是关键组件学习过程的一部分。

## 验证状态

运行默认测试套件：

```bash
julia --project=. -e 'using Pkg; Pkg.test()'
```

Chapter 43 在未设置真实模型目录时为 `178 passed + 1 explicit skip`，skip 明确
表示不会自动下载 checkpoint；设置
`LIFEAI_QWEN3_VL_2B_MODEL_DIR=/home/ubuntu/models/modelscope/Qwen/Qwen3-VL-2B-Instruct`
后，13-file SHA256、625-tensor header/shape/BF16/payload 验证加入同一专项，
合计 `190 / 190`。独立 Transformers 4.57.0 oracle 还覆盖一张确定性
`256×256` RGB image 的 exact patchify 与 11 个 vision stages。RTX 4090 D
Float32 strict `visual_embeddings` max/mean/relative L2/cosine 为
`6.771088e-5 / 2.2492045e-6 / 5.461097e-6 / 1.0`，
load/cold/warm 为 `5.934235821 / 11.319966811 / 0.024733474 s`。BF16
cross-backend boundary 的四项指标为
`0.890625 / 0.02120505 / 0.05465893 / 0.9985048`，load/cold/warm 为
`3.188056864 / 11.916055118 / 0.056884242 s`。cold 含首次 Julia/CUDA/kernel
编译，不是 steady benchmark；warm 是同输入且显式同步的第二次前向。

Chapter 44 默认专项为 `139 / 139`，覆盖 VL tokenizer profile、raw decode与
torchvision-compatible UInt8 resize、content-list chat、placeholder/mRoPE和完整
tiny Float32 decoder tensor parity。真实 prefill reference SHA256 为 Float32
`d7d3b58cea35cf90806bdd14ade7e453e1b486355b190d094ec95f852f6b60f5`、BF16
`711749d9cb0d2c33b34c6fc87a4f9dd06bbf7cc52b589daf01f0210bd58cb5ae`。RTX
4090 D 两种 dtype 的 80-stage gates 全部通过；sequence `76`、image tokens
`64`、raw max-abs `0`，Float32 final/logits max-abs 为
`0.00094986 / 0.00083363`、combined warm `0.703 s`，BF16 为
`6.9375 / 7.4375`、`0.751 s`。全模型 logical parameter bytes 为 Float32
`8,510,128,128`、BF16 `4,255,064,064`；BF16仍是跨后端边界，不是 strict
parity。

Chapter 45 默认专项为 `331 / 331`，其中 frozen DynamicCache fixture contract
`122 / 122`、cached prefill/two-step decode `170 / 170`、greedy timeline
`39 / 39`。真实 Float32 reference tensor/metadata SHA256 为
`a98812e25efb44c02ab9c06e974ab718724f35f2f1c686e4bdc395d856c03e81` /
`569fe3666b65ee2f497327e9ce9931f81652d5bdc32d44dfb9fb774435caccfc`；从头
重建逐字节一致，RTX 4090 D verifier exit 0。默认 BF16 CUDA 高层 smoke 也得到
相同 ids/text，但没有被混写成跨实现 strict gate。

Chapter 46 默认专项为 `313 / 313`，覆盖显式/极端 capacity、fixed storage
identity/bytes、HF/dynamic/static 有效 prefix、两步 decode、满容量原子性、
reset/reuse 与 public static greedy generation。真实 RTX 4090 D Float32 static
verifier 继续消费 Chapter 45 两个冻结 reference hash；BF16 只做 same-device
static/dynamic bitwise smoke。两种 dtype 的 32-token static GPU allocated bytes
分别少 `624,820,224 / 312,410,112`。最终交替顺序三样本的 F32 dynamic/static
latency 中位为 `0.616681 / 0.585846 s`，BF16 为 `0.849395 / 0.840655 s`；样本少且
有 GC/顺序敏感性，明确不作为 acceptance gate 或通用加速结论。

2026-08-21 Chapter 46 close 时以隔离 `Pkg.test()` 复核默认套件 exit 0，共
`9,307 passed`、
`1 intentional broken`、`0 failure / 0 error`；唯一 broken 是未设置真实 Qwen3-VL 模型目录
时的 Chapter 43 checkpoint 门禁。Episode 06
为 `1,866 / 1,866`，其中 Chapter 41 真实结果 contract 为 `60 / 60`，Chapter
25–35 的 per-report historical provenance 与原有非 GPU contracts 合计
`1,521 / 1,521`。该计数包含官方 30B-A3B immutable 资产契约、Float32/BF16 tiny
streaming、真实 parity/offload/cache 冻结报告契约、device LRU 生命周期/淘汰、
scan-thrashing、scattered dispatch/GC、generation-safe pointer/workspace reuse、
bounded miss pipeline、storage-aware worker sweep、decode-copy/buffer ownership，
以及 grouped-scattered 真实时延/traffic/materialization 合约；Episode 08 为 `244 / 244`，其中
Chapter 40 / 42 分别为 `126 / 126` 与 `118 / 118`；Episode 09 为
`648 passed / 1 intentional broken`，其中 Chapter 44/45 分别为
`139 / 139` 与 `331 / 331`；Episode 10 Chapter 46 为 `313 / 313`。首次隔离运行暴露 Chapter 44/45 fixture 使用的
`Base64` 未列入 test target；补齐标准库测试依赖后全套通过。Chapter 43 仍有未设置真实模型目录时的
`1 intentional broken`。默认计数不包含需显式启用的 XLA/CUDA accelerator
专项，也不把真实 Chapter 44 80-stage、Chapter 45 decode 或 Chapter 46 static-cache
verifier 混入默认测试数。
Chapter 24 compact dispatch 的 Reactant/XLA CPU 专项另计 `3 / 3`：
128 experts/top-8/64 tokens 的 route pairs 为 `512 / 8,192`，编译
`32.126 s`、steady median `38.616 ms`，对 dense oracle max-abs `9.09e-7`。
RTX 4090 D CUDA 专项另计 `228 / 228`，其中 Chapter 28/29/30/35/41 分别为
`13 / 13`、`90 / 90`、`11 / 11`、`29 / 29` 与 `47 / 47`；indexed kernels 的单-token/64-token
steady median 为 `0.365 / 0.377 ms`，相对 route-major baseline 加速
`1.32× / 1.57×`，64-token 相对单线程 CPU sparse 加速 `4.06×`；
workspace 缩减 `118.15×`，两组 max-abs 均低于 `6.56e-7`。官方
`2,048→768` 投影宽度的 BF16 indexed dispatch 为 `0.180 / 0.689 ms`
（1/8 token）；32/64 token 自动切换到 bucketed，分别从
`2.813 / 6.730 ms` 降至 `1.896 / 2.052 ms`，输出逐位一致。
纯设备 grouped BF16 WMMA 使用 `m32n8k16` 后，单投影在 32/64/128/256
token 相对 scalar grouped 达到 `1.03× / 1.18× / 1.61× / 2.32×`；
共享 padded workspace 且直接 combine 的完整实验路径相对现有 bucketed
dispatch 达到 `1.12× / 1.08× / 1.55× / 2.60×`。grouped 两种实现
输出逐位相同；相对 Float32-activation bucketed 的 max-abs ≤ `1.86e-5`。
Chapter 23 的真实 0.6B CUDA XLA 验收（同 uniform replay）38/38 token 一致、
decode `237.23` vs `23.66` tok/s，报告顶层 `closed=true`。Chapter 22 加真实 Qwen3-Embedding-0.6B 权重为 `103 / 103`；Chapter 21 加真实 loopback socket opt-in 为 `116 / 116`；compact fixed-chunk prefill 在 Reactant CPU 编译执行 `5 / 5` 通过。

Chapter 22 的真实 CPU BF16 reference 使用 PyTorch `2.7.1+cpu` /
Transformers `4.51.3`。LifeAI token ids 与 attention mask 逐项相同；
1024/512/256/128/64 维 embedding max-abs 为
`0.00360 / 0.00502 / 0.00667 / 0.00826 / 0.00927`，similarity
max-abs 全部低于 `0.00830`；五档共 15 组完整 top-k、semantic memory
首项全部一致，验收 JSON 为 `closed=true`。i9-14900K 上 8 条/35-token
batch 的资产校验、BF16 load、forward 为 `2.436 / 8.832 / 7.687 s`。
RTX 4090 D（driver `570.153.02`、CUDA runtime `12.9.0`）上相同 batch
的参数上传、cold forward、warm forward 为
`1.103 / 18.959 / 0.0641 s`，冷/热 embedding max-abs 为 `0`；CUDA
token/mask、五档数值、15 组 top-k 和 semantic memory 同样全部通过。

Chapter 21 的真实 resident-service 验收在唯一 PID 内完成 15 个独立 HTTP
请求，最终 health 为 15 completed / 0 failed、`load_count=1`、
`max_active=1`。三组 CUDA BF16 oracle 为 `96 / 96`；steady decode
`41.351 tok/s`，3,584+512 prefill/decode 为 `1.483 s / 41.351 tok/s`。
10 次复用 allocator drift 167,680 bytes；1,228 个 200 ms 样本最低
free 2,304 MiB（2.251 GiB）。冷 service constructor 仍需 205.32 s，
但常驻后的每个新客户端不会重复 load/transfer/compile。

Chapter 20 的真实 8B XLA 验收使用冻结 revision 与 deterministic CUDA
BF16 oracle：64-token 单 chunk、65-token 左填充和 3,584-token 多 chunk
三组共 `96 / 96` greedy tokens 一致。唯一 compact 参数树 291 leaves、
16,381,470,720 logical bytes，只做一次递归 device transfer；3,584
prefill `1.49764 s`，3,584+512 decode `41.132 tok/s`。8 次复用请求
allocator drift 为 234,752 bytes；1,225 个 200 ms `nvidia-smi` 样本的
最低物理 free 为 2,301 MiB，最终报告 `closed=true`。

Chapter 19 CUDA eager 日常入口专项 `80 / 80`；同一 8B BF16/4K profile
的 3,584 prefill 为 `46.849 s`，整窗 decode 为 `10.246 tok/s`，外部
最低 free 为 2,099 MiB。它继续承担 XLA daily profile 尚未覆盖的
temperature/top-k/top-p sampling。

Chapter 15 的离线 `63 / 63` 覆盖 CPU batched matmul F32 累加契约、向量化 vs 循环路径逐位一致（tied/untied）与 CUDA/XLA 资产 contract；CUDA opt-in（`LIFEAI_QWEN3_BF16_CUDA_0_6B/1_7B/4B_MODEL_DIR` 同进程 `Pkg.test`）`173 / 173` 通过。CUDA 三尺寸 16 步 greedy 与 HF BF16 全部一致，吞吐 15.3 / 14.1 / 8.1 tok/s，VRAM 峰值 ≤ 12.1 GiB；XLA BF16 prefill 编译 44.8 s、steady 1.36 ms，argmax/greedy 首 token 一致（`scripts/verify_qwen3_bf16_xla.jl`）。

Chapter 16 离线专项覆盖 RTN round-trip/打包语义（48 项）、量化树驱动 accel 前向（13 项）与 XLA/量化资产 contract。GPU/XLA 实测经脚本冻结：XLA compiled decode（`scripts/verify_qwen3_bf16_xla_decode.jl`）设备端 greedy steady 4.06 ms/token = 246 tok/s，两条编译路径 16 步 greedy 与 HF 全对；8B INT8（`scripts/verify_qwen3_quant_cuda.jl`）树 8.22 GiB、argmax 全对、greedy 14/16（第 15 token 近平局）；14B INT4 g128 树 8.38 GiB、prefill argmax 对、greedy 4/16（第 5 token 分歧）。量化吞吐 0.11—0.61 tok/s（每 token 全量反量化，带宽瓶颈，驻留验证非吞吐目标）。

Chapter 17 专项 `83 / 83` 覆盖 MSE candidate 局部不劣于 max-abs、outlier
严格改善、计划校验/优先级、streamed vs in-memory 逐 tensor 一致、
legacy API 位兼容、tied/untied LM head 与 14B tensor-byte/硬件 fixture。
Qwen3-14B 全分片 SHA256 与冻结 revision 一致；RTX 4090 D 实测全 INT8
参数 tree 14.487 GiB、VRAM 23.453 GiB、16/16 greedy、0.816 tok/s，
mixed RTN tree 12.093 GiB、VRAM 22.597 GiB、16/16、0.377 tok/s；
同布局 mixed MSE VRAM 22.521 GiB、full-logits error 更低但 greedy 4/16。
全 INT8 仅余约 54 MiB 显存，不视为有部署余量。

Chapter 18 专项覆盖 activation-weighted candidate 局部不劣于 max-abs、
偏斜 activation fixture 严格改善、统计契约 fail-closed、CPU/accelerated
采集逐值一致、streamed/in-memory 逐 tensor 一致，以及 calibration/plan/
14B 硬件资产 checksum。RTX 4090 D 实测 256-token 校准 `248.32 s`、
量化加载 `489.23 s`、tree `12.093 GiB`、VRAM `21.474 GiB`；
full-logits max/mean error `3.4238 / 0.42865`，greedy 4/16、第 5 token
首次分歧。相较 mixed RTN，max/mean error 均略低但生成轨迹显著更差；
相较 weight-MSE，max 更低、mean 更高而 greedy 相同。

Chapter 14 的离线 `77 / 77` 覆盖 BF16 位保真加载、混合精度算子语义、路径确定性与 cached-decode 逐位等价、BF16 资产/parity contract。opt-in：0.6B/1.7B/4B BF16 integration 同进程 `Pkg.test` 中 Chapter 14 专项 `205 / 205` 通过；8B BF16 integration 用独立进程 + `--heap-size-hint=2G` 跑 `125 / 125` 通过（峰值 RSS 18.53 GiB）。四尺寸 16 步 greedy token 与 HF BF16 全部一致，logits max-abs ≤ 0.72（mean ≤ 0.073），blocks 尺度感知误差 ≤ 1.49e-2，embedding 位精确。

Chapter 13 的离线 `283 / 283` 覆盖流式 reader 严格性（44 项）、流式 vs in-memory 逐位一致（23 项）与 8B/14B/32B 资产/parity contract；带 `LIFEAI_QWEN3_8B/14B/32B_MODEL_DIR` 的 opt-in 全套 `689 / 689` 通过（integration 406 项，重算逐层流式 parity）。8B/14B/32B 流式峰值 RSS 分别 6.94 / 8.84 / 8.87 GiB（对照 Float32 全量 30.51 / 55.02 / 122.06 GiB），logits max-abs ≤ `3.05e-5`，decode ≤ `4.01e-5`，argmax 全一致。注意 opt-in 协议：tied 尺寸与 streamed 尺寸的 integration 必须分两个 `Pkg.test` 进程运行（同进程堆累积会 OOM）。block 级中间激活用尺度感知容差（scaled ≤ 1e-5，实测最差 6.9e-7），归一化输出用绝对容差。

Chapter 11 的 `91 / 91` 包含：六个 frozen config 的 revision/checksum、自动识别、错配/RoPE 语义漂移/MoE 拒绝，六套完整 depth/width topology 和精确参数量共 80 项；untied LM head、`Q width > hidden`、GQA dynamic/static cache 的缩小 32B 形态共 11 项。

Chapter 12 的离线 `85 / 85` 冻结 1.7B/4B 全部资产 checksum、分片清单与实测 parity 结果；带 `LIFEAI_QWEN3_1_7B_MODEL_DIR` / `LIFEAI_QWEN3_4B_MODEL_DIR` 的 opt-in integration 共 `209 / 209` 通过（含 1.7B 57 项、4B 67 项），重算文件尺寸、variant 识别、精确参数量与全部逐层/decode 断言。1.7B 的 final hidden / logits / decode max-abs 为 `1.72e-4 / 9.35e-5 / 3.05e-5`，4B 为 `1.07e-4 / 3.53e-5 / 2.00e-5`，argmax 全一致；4B 真实 3 分片 index 加载 32.0 s，峰值内存在 30 GiB 内。

使用 `Qwen/Qwen3-0.6B` revision `c1899de289a04d12100db370d81485cdf75e47ca` 的真实 BF16 权重和 Transformers Float32 reference，opt-in integration 35 / 35 通过。final hidden max-abs 为 `7.43866e-5`，full logits 为 `5.67436e-5`，dynamic/static decode logits 均为 `4.48227e-5`，下一 token argmax 全部一致。详细版本、容差、逐层误差、checksum 与内存记录见 Chapter 07 文档。

同一 revision 的 Chapter 08 真实 tokenizer/text integration 70 / 70 通过：6 组多语种/Unicode/代码/special-token corpus 和 4 组基础 chat 的 strings/spans/ids 完全一致；raw 与 chat greedy 共 6 step 的 token ids、停止位置和文本完全一致，global logits max-abs `5.054474e-5`。chat prompt 的 full/dynamic/static 输出均为 `"hello"` 并在相同 EOS 停止。

Chapter 09 的官方 sampling reference 使用 Transformers 4.51.0、16 个固定 uniforms 和同一 Float32 compute reference：sampled integration `86 / 86` 通过，raw/filtered/probability global max-abs 分别为 `6.67572e-5`、`3.05176e-5`、`5.90086e-6`。同版本的独立 RoPE fixture 覆盖 position 0/2048/32767/40959，默认专项 `30 / 30` 通过。

Chapter 10 GPT-2 124M opt-in integration `82 / 82` 通过：tokenizer artifact/checkpoint round-trip 与 10 组 corpus 的 strings/spans/ids/bytes 完全一致；embedding max-abs 为 0，12 blocks 全局最大 `4.8828125e-4`，final hidden `7.05719e-5`，full logits `1.0681152e-4`；full/dynamic/static 的 8-step greedy ids/text 完全一致，step logits global max-abs `1.2207031e-4`。

Qwen3-0.6B CPU benchmark 在 Intel Core Ultra 7 270K Plus 上完成；16/64/256-token prompt 的 dynamic cache decode 分别为 14.28/14.77/10.95 tok/s，256-token 时相对 full recompute 加速 10.33×。RTX 5080 CUDA 的相同三组 dynamic 为 86.06/84.60/67.30 tok/s，static 为 81.55/82.17/81.99 tok/s，三组 correctness 全通过。Reactant-XLA GPU 的 16+2 静态 cache steady decode 为 137.89 tok/s，prefill/decode max-abs `0.01609 / 0.01151`，在 `atol=2e-2, rtol=5e-3` 下通过且 argmax 全一致；cold compile 和 11.59 GiB BFC allocator 成本单独记录。完整 raw samples 见 `benchmark_results/week09/`。

GPT-2 124M 的 16/64/256-token CPU dynamic decode 为 58.71/55.76/33.86 tok/s，CUDA dynamic 为 352.13/339.24/269.92 tok/s；对应 CUDA static 为 329.42/339.46/321.67 tok/s。所有 full/dynamic/static correctness 均通过，完整 warm-up、steady samples、RSS/cache bytes 与同步口径见 `benchmark_results/week10/`。

Chapter 05 三 seed（20260720–22）跨 tokenizer 对照记录于 `benchmark_results/week05/`：character / byte / byte_bpe 的 tokens per byte 为 0.3717 / 1.0000 / 0.7139，final BPB 3.0753 / 8.1890 / 6.7614；byte 与 byte-BPE 对 unseen UTF-8 lossless 且 validation unknown 率为 0，character 为 19.6%（其 BPB 不可与 lossless tokenizer 直接排名）。

Chapter 06 GQA benchmark（CPU）记录于 `benchmark_results/week06/`：固定形状下 KV cache 内存严格按 `num_kv_heads / num_heads` 缩减（8 / 4 / 1 heads 对应 1024 / 512 / 128 KiB），dynamic decode 吞吐 2097 / 2484 / 3131 tok/s，全部配置 correctness 为 true。默认测试、XLA 专项测试和硬件 benchmark 仍是三类不同证据。

## 当前边界

以下能力尚未实现，不应从现有 GPT demo 或已完成的结构 parity 推断为已经具备：

- GPT-2 的 WebText 从零训练、论文 zero-shot quality、其他尺寸和非 causal-LM heads；Chapter 10 只完成 124M 官方 checkpoint 的 Float32 推理/架构复现。
- 通用 Jinja chat template engine 仍未实现；Chapter 36 已按冻结官方模板逐分支完成 Qwen3
  tools/tool-role、JSON schema 工具注入与 agent loop，但该实现只接受已知模板 SHA256。
- BF16/量化训练、FP8、完整 GPTQ/AWQ/Hessian/block reconstruction、
  KV cache/激活量化与完整生产级 MoE sparse accelerator；32B GPU 驻留
  （INT4 约 16.4 GiB）仍出界。Chapter 24–35、41 已完成 CPU Float32 correctness、
  tiny/官方 30B Transformers parity、Float32/native BF16 active-expert streaming、
  Reactant/XLA CPU compact fallback、RTX 4090 D CUDA indexed/bucketed/grouped
  kernels、40K-capacity resident/offload session、device cache 与 scalar/grouped
  scattered paths、bounded pointer/workspace reuse、raw/final host buffers 与
  current-layer parallel miss reads；但 full-window 40K prefill/长生成、
  layer-ahead prefetch、grouped workspace byte cap 和 concurrent-session dispatch
  尚未完成。严格相邻 shard coalescing 已实现，但因破坏
  I/O/decode overlap 而不作为默认；多维 decode 的冗余同 dtype copy 已移除；
  pinned async 已可用，但本机没有胜过 pageable；cold/revisit worker sweep 已完成到 8 workers。
  Chapter 18 只实现 diagonal activation second-moment 加权，并且与 Chapter 17
  weight-MSE 一样不保证 greedy fidelity；量化推理仍每 token 全量反量化。
  XLA 日常部署目前为 Qwen3-8B、batch 1、greedy、4K 总窗口；device-side
  sampling、通用动态 batch、40K 长窗和 fused/FlashAttention 未完成。
  resident service 只提供 loopback 单模型 strict subset，不包含 TLS、
  authentication、多租户或动态 batching；server 退出后仍需重新加载编译。
  Reactant kernel/autotune cache 不是完整 executable cache。
- Qwen3 128K YaRN / RoPE scaling；六个冻结 checkpoint 的原生 `max_position_embeddings` 均为 40,960，非空 `rope_scaling` 仍 fail closed。
- 长期运行的模型质量与较大规模真实语料训练；Chapter 37 已建立 MMLU/GSM8K 基线，
  但只覆盖 0.6B/1.7B/4B、8 个 subject、0-shot、greedy 单次，没有 5-shot、多 seed
  方差，也没有 8B 及以上。
- 适合 tied embedding 的统一初始化基线、低精度专项与真实规模组件对照。
- 实验注册、超参数搜索、分布式训练和面向生产的性能评估。
- 更大、更自然的跨请求记忆任务、失败/部分经验 schema、ANN/reranker、通用 redaction/摘要/遗忘、
  并发 writer 与完整 agent memory policy；Chapter 39 的 source journal 和 Chapter 42 的显式 clean
  environment-event 写回/fresh-load exact-spec 检索已完成，但仍是 single writer。同 run ID 幂等，
  不同 run ID 仍可重复记录同一事实。
- 任务规划与反思，以及 tools 版 `/api/generate`；工具调用协议已在 Chapter 36
  完成 HF 逐字节 parity 与单请求内闭环，任务级质量对照已由 Chapter 38 完成，
  但当前仍是按冻结官方模板手写的 renderer，不是通用 Jinja 引擎。
- Qwen3-VL 批量入口已支持动态与预分配缓存、贪心生成和可重放采样。运行中替换已结束的会话、
  音频理解、整图编译和跨后端的长生成分歧仍待后续工作。
- 连续动作、动力学、外部 simulator 和真实设备适配器；Chapter 40/42 只有确定性离散 GridWorld、
  enum action、硬预算与 clean-success memory policy。生产 retrieval 强制 exact-spec，cross-spec 只用于
  diagnostic distractor。
- 机器人运行所需的实时性、容错和物理安全机制；timeout、execution failure、e-stop 与 idempotent
  action safety 尚未形成跨 adapter 契约。
- 在线学习、持续学习与个体长期成长。

## 建议的近期里程碑

### Milestone A：建立可恢复、可评估、可比较的实验基线（已完成）

完成记录：Chapter 03 已于 2026-07-18 Closed；默认测试 654 / 654 通过，四后端基线均完成 correctness 与性能记录。

### Milestone B：推进模型组件、Tokenizer 与中文训练（已完成主体）

- RMSNorm、SwiGLU、embedding / lm_head 权重共享独立开关与对照实验。（Chapter 04 已完成，2026-07-19 Closed）
- 无 OOV、完全可逆的 byte-level baseline，deterministic byte-BPE、版本化 Tokenizer artifact 与 fingerprint。（Chapter 05 已完成，2026-07-21 Closed）
- 来源、许可、checksum、文档级切分可追踪的中文语料训练流程与 bits-per-byte 评估口径。（Chapter 05 已完成）

### Milestone B'：复现 Qwen3 并以 HF 权重验证（已完成）

- 实现 GQA 与 QK-Norm，使模型结构与 Qwen3 dense 同构；复用 KV Cache correctness / benchmark 验证 cache 布局与 decode 收益。（Chapter 06 已完成，2026-07-22 Closed）
- 解决 RoPE rotate_half 适配，实现 safetensors / bfloat16 权重加载、HF `config.json` 解析与参数名映射；用 token-id fixture 对齐 Qwen3-0.6B 逐层 hidden states、logits 与 KV Cache decode。（Chapter 07 已完成，2026-07-22 Closed）
- 导入 HF `tokenizer.json`（byte-level BPE、byte↔unicode 映射、regex pre-tokenization、special tokens），完成基础 chat template 与 text→text 端到端一致性验证。（Chapter 08 已完成，2026-07-22 Closed）

完成标准已满足：LifeAI.jl 能从本地加载 Qwen3-0.6B 官方权重和同 revision tokenizer，在明确 Float32 容差下与 HF logits 对齐，并以 full / dynamic / static KV Cache 产生完全相同的 greedy token 序列和文本。

### Milestone B''：深化 Qwen3 真实生成与框架性能（已完成）

- 复现官方 temperature/top-k/top-p sampling，比较候选分布并用固定 uniform 流跨框架重放。（Chapter 09 已完成）
- 验证长位置 RoPE 边界和多 prompt length 的 full/dynamic/static cache correctness。（Chapter 09 已完成）
- 建立 Qwen3-0.6B CPU、CUDA/XLA 的 load/prefill/decode/RSS/cache benchmark。（Chapter 09 已完成）

完成标准已满足：官方 sampling 的候选 ids、filtered logits/probabilities 和固定 uniform token 与 Transformers 对齐；真实模型性能结论有原始实验条件和可重复命令，且没有把 BF16 storage 误写为 native BF16 compute。

### Milestone B'''：验证第二种经典 decoder 架构（已完成）

- 以 GPT-2 124M 验证 learned absolute position、LayerNorm + GELU-New、带 bias MHA/MLP 与 HF Conv1D/fused-QKV 权重布局。（Chapter 10 已完成）
- 严格导入 GPT-2 byte-level BPE，并完成 tokenizer→逐层 logits→KV cache→greedy text parity。（Chapter 10 已完成）
- 复用 CPU/CUDA/XLA 验证体系，区分官方 checkpoint 推理复现与未执行的 WebText 从零训练/论文质量复现。（Chapter 10 已完成）

完成标准已满足：checkpoint revision/reference 环境已冻结；GPT-2 124M tokenizer、逐层 hidden/logits、full/dynamic/static generation 与 HF 对齐；默认回归、CUDA 和缩小 XLA smoke 均通过。

### Milestone B''''：补齐 Qwen3 dense family contract（已完成）

- 冻结六个官方 dense 尺寸的 revision、config checksum、width/depth、tied head 与精确参数量。（Chapter 11）
- 显式识别官方 variant，同时保留兼容 custom dense config；错配 variant fail closed。（Chapter 11）
- 用完整 topology 和缩小的 untied + 宽 attention 模型覆盖 0.6B 单尺寸真实验证没有触达的结构分支。（Chapter 11）

完成标准：六个官方 config/topology/参数量进入默认离线测试，tied/untied 与
`Q width > hidden` 的参数映射和 cache 路径均通过；文档不得把 1.7B—32B
结构覆盖写成真实大权重 parity。

完成标准已满足：六个官方尺寸均有 immutable config fixture、完整 topology
和精确参数量；untied + 宽 attention 的缩小 32B 形态通过三路 cache，默认
全套 `4284 / 4284` 通过。

### Milestone B''''': 真实权重 parity 扩展到可实跑的 family 尺寸（已完成）

- 下载 1.7B / 4B 冻结 revision 完整资产并记录全文件 checksum。（Chapter 12 已完成）
- 用同一 token-id fixture 生成 Transformers Float32 reference，验证逐层
  hidden、logits 与 dynamic/static decode 对齐；两尺寸均走真实分片
  index，1.7B 覆盖 `Q width == hidden` 真实分支。（Chapter 12 已完成）
- loader 零改动一次通过，未发现尺寸相关 bug；0.6B / GPT-2 既有 parity
  无回归。（Chapter 12 已完成）

完成标准已满足：两个尺寸在显式容差内逐层对齐且 argmax 一致（默认全套
`4369 / 4369`，opt-in `209 / 209`）；离线 checksum/parity fixture 进入
默认测试；8B+ 不可实跑的边界保持明确。

### Milestone B'''''': 流式加载完成 8B/14B/32B 真实权重验证（已完成）

- header-only safetensors 索引、按需单 tensor 读取与逐层流式
  forward/decode，与 in-memory 路径逐位一致。（Chapter 13 已完成）
- accelerate disk offload 生成 Float32 同口径 reference；8B/14B/32B
  逐层 parity 全部通过，untied LM head 获真实证据。（Chapter 13 已完成）
- 尺度感知 block 容差与分进程测试协议进入默认套件与文档。（Chapter 13
  已完成）

完成标准已满足：六尺寸真实权重逐层验证闭环完成（默认全套
`4652 / 4652`，week13 opt-in `689 / 689`）；32B 峰值 RSS 8.9 GiB 实测
记录在案。

### Milestone B''''''': native BF16 混合精度推理（已完成）

- BF16 位保真加载与参数内存减半；独立推理路径逐算子镜像 HF 混合精度
  契约。（Chapter 14 已完成）
- 0.6B/1.7B/4B/8B 与 HF BF16 逐层对齐、argmax 零失配、16 步 greedy
  token 序列完全一致。（Chapter 14 已完成）
- 8B 全量驻留 greedy 生成与内存实测；分块升精度 + 显式 GC + heap
  hint 的内存工程协议。（Chapter 14 已完成）

完成标准已满足：默认全套 `4729 / 4729`，BF16 opt-in `205 / 205` 与
8B 独立进程 `125 / 125` 全绿；容差、greedy 序列与内存实测冻结进
离线 fixture。

### Milestone B'''''''': BF16 推理落地 CUDA/XLA（已完成）

- 设备通用向量化 BF16 路径，CPU 上与循环路径逐位相同。（Chapter 15
  已完成）
- 0.6B/1.7B/4B CUDA parity/greedy 全对，吞吐 8—15 tok/s（CPU 的
  33—92 倍）。（Chapter 15 已完成）
- Reactant XLA BF16 编译 prefill 通过（steady 1.36 ms）。（Chapter 15
  已完成）

完成标准已满足：默认全套 `4792 / 4792`、CUDA opt-in `173 / 173`
全绿；吞吐/VRAM/编译耗时冻结进离线 fixture；推理主战场移至
CUDA/XLA。

### Milestone B''''''''': XLA 编译生成与量化驻留（已完成）

- XLA BF16 static-cache decode 编译，设备端 greedy 闭环 246 tok/s
  （eager 16.1×），greedy 与 HF 全对。（Chapter 16 已完成）
- RTN INT8/INT4 量化：8B 与 14B 首次 GPU 驻留；8B token 行为近乎
  无损，14B INT4 漂移精确量化记录。（Chapter 16 已完成）

完成标准已满足：XLA 吞吐目标 ≥10× 达成；量化离线语义测试、GPU 驻留
实测与行为记录冻结进 fixture；默认全套无回归。

### Milestone B'''''''''': 校准实验与预算化混合精度（已完成）

- reconstruction-MSE INT4 scale search 保证每个 row/group 在冻结
  candidates 中不劣于 max-abs baseline，Chapter 16 RTN 默认保持位兼容。
- 一份 `QuantizationPlan` 同时驱动 streamed/in-memory 路径，可按层、
  投影与 LM head 选择 INT4/INT8/BF16；真实树统计与 topology 估算逐
  byte 相同。
- RTX 4090 D 上用冻结 Qwen3-14B/BF16 reference 比较全 INT8、mixed
  MSE 与同布局 mixed RTN；全 INT8/mixed RTN 16/16，MSE 4/16。

完成标准已满足：默认 `4953 / 4953`、Chapter 17 `83 / 83`；全模型 checksum、
reference checksum、GPU 驻留/误差/greedy 指标进入 fixture。MSE 降低
full-logits 全局误差却损害 greedy 的负结果被保留，未包装成质量提升。

### Milestone B2：独立 token 的 diagonal activation-aware 校准（已完成）

- 冻结与评测 prompt 分离的多语种/代码/数学 token fixture、tokenizer
  revision 与 checksum。
- native BF16 流式采集每层 Q/K/V/O、gate/up/down 和 untied LM head
  输入二阶矩；CPU 数组上的 loop 与 device-generic accelerated 路径逐值一致。
- `:activation_mse` 共用 Chapter 17 packed INT4/预算与 plan；缺失或非法
  stats fail closed，streamed/in-memory 逐 tensor 相同。
- 14B/RTX 4090 D 同布局对照按负结果关闭：activation-aware 4/16，
  没有保住 mixed RTN 16/16。

完成标准已满足：实现、离线测试、校准 provenance、模型/reference
checksum、GPU 驻留/误差/greedy 指标均进入 fixture；没有把 diagonal
近似包装成完整 AWQ/GPTQ 或质量提升。

### Milestone B3：Qwen3-8B XLA single-residency 日常部署（已完成）

- 逐层 streamed BF16 loader 直接产生 compact packed 参数树，应用侧只
  保留一棵 device 参数树、一次递归 transfer。（Chapter 20 已完成）
- 固定形状 64-token prefill 和单 token decode 共用 4K 静态 KV；分块
  cache 写入从 64 次 DUS 合并为每层 K/V 各一次。（Chapter 20 已完成）
- RTX 4090 D 完成 3,584+512 整窗、8 次复用、96-token CUDA parity 与
  200 ms 连续显存验收。（Chapter 20 已完成）

完成标准已满足：prefill 1.498 s、decode 41.13 tok/s，最低物理 free
2.247 GiB；benchmark 只有全部门槛通过才以零状态退出。

### Milestone B4：Qwen3-8B XLA 常驻服务（已完成）

- 唯一 compiled session 接入 loopback HTTP，loader 只运行一次，静态 KV
  由 single-flight lock 保护。（Chapter 21 已完成）
- strict `/api/generate` 支持 buffered/NDJSON、UTF-8 安全 token streaming、
  1 MiB body 和 4K context/options fail-closed 门禁。（Chapter 21 已完成）
- 4090 D 完成 15 个跨连接请求、96-token CUDA parity、并发串行化、
  3,584+512 整窗和 200 ms 显存验收。（Chapter 21 已完成）

完成标准已满足：load_count 1，15/15 请求成功，整窗 41.35 tok/s，
最低物理 free 2.251 GiB；常驻摊销冷启动，但不宣称跨进程 executable
cache 已实现。

### Milestone B5：Qwen3-VL vision tower 与真实权重 parity（已完成）

- 冻结 Qwen3-VL-2B-Instruct 的 ModelScope/Hugging Face 双 registry
  revision、13-file checksum、strict nested config 和 625-tensor shape/dtype
  contract。（Chapter 43 已完成）
- 实现预处理后 resize geometry、grid/token count、官方 merge-order patchify，
  以及 3D patch projection、position interpolation、vision RoPE、24 blocks、
  未 merge 的 `patch_hidden_state`、三份 merge 后的 DeepStack features 和
  main-merger `visual_embeddings`。（Chapter 43 已完成）
- RTX 4090 D Float32 对 Transformers 4.57.0 完成逐 stage strict parity；
  BF16 full forward 已实跑；`visual_embeddings` max/mean/relative L2/cosine
  为 `0.890625 / 0.02120505 / 0.05465893 / 0.9985048`，只作为跨后端
  数值边界。（Chapter 43 已完成）

完成标准已满足：真实 checkpoint 的 625 个 BF16 tensor、
`2,127,532,032` 参数和 `4,255,064,064` payload bytes 全部校验；Float32
`visual_embeddings` max/mean/relative L2/cosine 为
`6.771088e-5 / 2.2492045e-6 / 5.461097e-6 / 1.0`。这一里程碑只关闭 vision-only
架构；raw processor/chat 与 decoder prefill 已由下一里程碑单独关闭。

### Milestone B6：Qwen3-VL raw processor/chat 与 decoder prefill（已完成）

- 实现 raw PNG/JPEG/RGB decode、官方 fast processor 的 CPU UInt8 bicubic、
  normalize、patchify和 exact raw-pixel reference。（Chapter 44 已完成）
- 冻结 Qwen3-VL tokenizer profile与 content-list chat template，实现 image
  placeholder expansion、T/H/W mRoPE、visual mask和 prompt-specific
  `rope_deltas`。（Chapter 44 已完成）
- 实现完整 28-layer Float32/BFloat16 decoder prefill：main visual embeddings
  替换 image-token embedding，三份 DeepStack features 在 decoder layers
  `0/1/2` 后注入 visual rows，并完成 final norm与 tied logits projection。
  （Chapter 44 已完成）
- deterministic tiny 完整 tensor oracle 与官方 2B RTX 4090 D 统一 verifier 均已
  通过；Float32 作为 strict gate，BF16 只记录 CPU/CUDA 跨后端边界。
  （Chapter 44 已完成）

完成标准已满足：默认专项 `139 / 139`；Float32/BF16 reference SHA256 分别为
`d7d3b58c…b60f5` / `711749d9…cb5ae`；两种 dtype 的 80-stage gates 均通过，
raw max-abs `0`。Float32 final/logits max-abs 为
`0.00094986 / 0.00083363`，BF16 为 `6.9375 / 7.4375`。本章的 cache-free
边界已由 Chapter 45 的动态生成里程碑继续闭合。

### Milestone B7：Qwen3-VL dynamic decode 与单图 generation（已完成）

- 新增请求级 `Qwen3VLKVCache`：每层只保存 `(head_dim, kv_heads, tokens,
  batch)` 的 K/V，不保存 GQA repeat；cached prefill 与单 token decode 共用同一
  QK-Norm、mRoPE、attention 和 MLP 数值路径。（Chapter 45 已完成）
- 将 physical cache `position` 与 prompt-specific `rope_delta` 分离；下一 token
  的三轴坐标为 `position + rope_delta`，并在 prefill 入口校验 delta 与实际
  position layout 一致。（Chapter 45 已完成）
- 新增低层 token generation 和高层 raw single-image chat API；第一枚 token
  直接取 prefill 最后位置 logits，之后只把已选 token 送入 decode，EOS 与
  `max_new_tokens` 语义已冻结。（Chapter 45 已完成）
- tiny Transformers DynamicCache oracle 冻结四层 K/V、hidden/logits 和两步
  prefix invariance；官方 2B Float32 exporter/reference 与 RTX 4090 D verifier
  完成四阶段严格门禁。（Chapter 45 已完成）

完成标准已满足：tiny fixture SHA256
`7b20111e43aa9efd2aae0be3f4a740ab1fdeaff9bd0a6ffd0bfef49adfeeffd8`；真实
reference tensor/metadata SHA256 为 `a98812e…3e81` / `569fe366…cfc`。sequence
`76` 的 cache 长度为 `76→77→78→79`，`rope_delta=-56`，decode mRoPE 坐标
为 `20/21/22`；四阶段 max-abs 不超过 `4.0055e-5`，生成 token/text exact。
最终 F32 cache 为 `18,120,704` bytes。Chapter 45 的 dynamic `cat` 每步重新
分配/复制，所以它关闭 correctness，而不是静态容量、长上下文或 steady-state 性能
边界；bounded static K/V 已由 Chapter 46 继续关闭，whole-loop workspace reuse、
长生成、multi-image/video、batch/padding 与 sampling 仍待后续章节。

### Milestone B8：Qwen3-VL bounded static KV 与 request reuse（已完成）

- 新增显式容量的 `Qwen3VLStaticKVCache`，每层 K/V backing storage 固定为
  `(head_dim, kv_heads, capacity, batch)`；dtype/device 跟随 text embedding，低层
  API 不允许省略 capacity。（Chapter 46 已完成）
- static prefill/decode 只向预分配 view 写入当前 slice，attention 只读取
  `1:position` 有效 prefix；cache object、layer arrays 与 logical storage bytes 在
  token 增长期间保持不变。（Chapter 46 已完成）
- reset 可只清 logical state，也可显式清零 storage；同一 allocation 重新 prefill/
  decode 后继续匹配 frozen oracle。capacity `8/9/10` 与 overflow 原子性已钉死。
  （Chapter 46 已完成）
- 高层 generation 接受 `cache=:dynamic/:static`；static 默认只推导本请求精确
  processed capacity，也可接受更大显式 budget，容量不足或参数混用 fail closed。
  （Chapter 46 已完成）
- RTX 4090 D Float32 capacity-128 verifier 对 56 个 K/V device buffers 做
  identity/pointer/nonalias/reset 门禁，并证明四阶段 static/dynamic prefix/logits
  bitwise；32-token 对照减少 `624,820,224` GPU allocated bytes，latency 只作
  三样本观察而不作 gate。（Chapter 46 已完成）

完成标准已满足：Chapter 45 HF `DynamicCache` fixture、LifeAI dynamic 与 static
三路在 prefill/两次 decode 的全四层有效 K/V、hidden/logits 与 greedy timeline
一致；reset/reuse、固定 storage identity/bytes 和公共 generation 选择均进入默认
离线回归。真实 Float32 四阶段 HF max-abs 保持
`3.86238e-5 / 4.00543e-5 / 2.95639e-5 / 2.90871e-5`，capacity 128 固定
K/V payload 为 `29,360,128` bytes。实现过程中还发现 Julia keyword 参数不参与 method dispatch：按 keyword
cache 类型写两个同名 prefill 会覆盖旧方法并阻断预编译，最终改为显式 `_static`
API，并只在 positional cache helper 上做类型分派。该里程碑不声称 decoder
workspace 零分配、CUDA Graph/XLA 编译或长上下文性能已完成；Episode 10 因此保持
Open。

### Milestone C：建立最小有状态智能体与环境闭环（主体已完成）

- Qwen3-Embedding-0.6B 与内存内 exact semantic memory baseline 已完成，
  但尚未接入跨 step 状态或 policy。（Chapter 22 已完成）
- 工具协议与单请求内多 step 闭环已完成：官方 chat template 全分支逐字节
  parity、沙箱化工具注册、`<tool_call>` 解析与合法性判定，以及不加载模型
  即可复算每轮 prompt sha256 的 replay 测试。（Chapter 36 已完成）
- 跨请求 source journal、exact retrieval policy、memory-aware trace 与三臂任务集
  已实现；相关/干扰 prompt 在真实 Qwen3-4B tokenizer 下 12 / 12 等 token。
  冻结 Qwen3-Embedding/Qwen3-4B 的真实 retrieval 为 `12/12`，三臂为
  `0/12 / 12/12 / 0/12`，36 / 36 轨迹跨进程 replay。（Chapter 39 已完成）
- 与具体机器人无关的 observation/action/transition/environment 接口、hidden-wall GridWorld、BFS oracle、
  环境终态评分和联合 replay 已完成。（Chapter 40 已完成）
- clean successful episode 的显式 policy writeback、authoritative-spec/source binding、fresh-load CPU exact
  retrieval 与无反馈三臂已完成；真实 Qwen3-8B 为 `0/8 / 7/8 / 0/8`，32 条轨迹 tokenizer-only replay。
  （Chapter 42 已完成）
- 保持模型后端可替换，使当前小 GPT、Qwen3 复现权重或后续多模态模型都能接入。

工具、记忆和环境三个主体部件已经具备：Chapter 39 提供独立 `AgentMemory` source journal；
Chapter 40 提供与模型无关的 observation/action/transition/environment 契约和 BFS policy oracle，
Qwen3 adapter 在确定性 simulator 中根据新 observation 改变动作；Chapter 42 把 clean successful
episode 经显式 policy 写入同一 journal，fresh-load 后再以 exact-spec context 影响后续无反馈决策。
完整 writer/reader prompt、工具、环境和 writeback evidence 均可由第二进程 replay。“感知 → 记忆 →
决策”的最小确定性链已经闭合，但真实传感器、动力学，以及 timeout/execution failure/e-stop/idempotent
action 等跨 adapter 安全仍不在当前结论内。

## 长期能力地图

| 主线 | 当前状态 | 下一关键缺口 |
| --- | --- | --- |
| 模型基本组件 | Qwen3 六尺寸真实权重 parity 全闭环 + native BF16 推理 + CUDA/XLA 加速 + 8B XLA single-residency 4K greedy 部署/常驻服务 + 可预算 INT4/INT8/BF16 计划与 diagonal activation-aware 校准（14B RTN 16/16，weight/activation MSE 均 4/16）；30B-A3B MoE grouped/scalar scattered cache；Qwen3-VL-2B raw processor/content-list chat、vision tower、DeepStack/mRoPE injection、decoder prefill、dynamic KV baseline、bounded static KV/reset、单图 greedy generation Float32 strict parity，以及 BF16 decode 的 attention、MLP、RoPE、QK norm、hidden norm、gate/up、residual、tied logits、QKV 与 token embedding scratch；GPT-2 真实 parity；流式加载；五类版本化 Tokenizer 与中文数据管线 | Qwen3-VL BF16 decode 的 profiled 最后一步已是 `0` GPU bytes，稳态一步 CPU 分配是 `0` bytes；采样到的第一次 decode CPU 和 GPU 都是 `0` bytes，warmup 的第一次构建仍要分配。256-token prefill CPU 是 `5,657,880` bytes。BF16 自由生成与 HF Float32 仍在 step 70 分叉；另有完整 AWQ/GPTQ 或量化 GEMM |
| 高效训练与推理 | modern / GQA / rotate_half 已兼容 Zygote / XLA 与两类 KV Cache；Qwen3-0.6B compiled decode、Qwen3-8B 4K XLA single-residency/service 与 30B-A3B BF16 offload/cache/grouped-scattered + bounded reuse/storage-verified parallel miss 已在 GPU 实证；adjacent coalescing 负结果与 decode copy-elision 正结果已冻结 | route/attention 临时数组复用、grouped workspace byte cap、fused/FlashAttention、动态 batch、低精度 kernel 与长上下文专项 |
| 智能体核心 | 官方 chat template 全分支 HF 逐字节 parity + 沙箱化工具与单请求多 step + 工具任务成功率配对测量 + append-only source journal/exact retrieval + clean environment-event 显式写回/exact-spec context + observation/action/transition 联合 replay | ANN/reranker、通用 redaction/forgetting、并发 writer、planning 与反思 |
| 多模态感知 | Qwen3-VL-2B 已从 raw image、content-list chat、exact pixels/grid/tokens/T/H/W mRoPE 接到 per-temporal-frame vision tower、main/DeepStack visual injection、dynamic/bounded-static KV、reset/reuse、单 token decode、真实 greedy image-to-text，BF16 decode attention scratch、跨层 MLP activation scratch、跨层 QK RoPE scratch，以及跨层 QK norm、hidden norm、gate/up、residual、tied logits、QKV 与 token embedding scratch。Float32 GPU 四阶段 strict gate 通过。256-token HF Float32 oracle 上，Float32 CUDA teacher-forced 为 256/256；BF16 自由生成的 128/256 在 step 70 分叉。position `107 / 203 / 331` 的最后一步 GPU allocation 是 `0` bytes | 稳态一步 CPU 分配是 `0` bytes。采样到的第一次 decode CPU 和 GPU 都是 `0` bytes，warmup 的第一次构建仍要分配。256-token prefill CPU 是 `5,657,880` bytes。strided GEMM 不逐位，也不把最终 logits 升成 Float32。Chapter 148 sampling CPU 与真实 PRO 5000 GPU 已通过，默认集成 `16,825` 项通过；Chapter 149 已完成 raw 双图 CPU/真实 GPU 验收；Chapter 151–152 接入容器视频，Chapter 157–158 完成长视频显存实测及左补齐批量生成。Chapter 159–160 增加批量静态缓存、可重放采样和 BF16 短请求参考。后续关注整图编译和视频回答质量 |
| 具身闭环 | GridWorld 任务记忆与动作安全契约已验证。外部 MuJoCo 进程支持连续动作、视觉到达和接触推物，Chapter 156 的真实 VLM 在固定布局上完成两类任务 | 扩大仿真任务和布局覆盖，评估长回合成功率 |
| 持续学习与生命感 | 处于愿景阶段 | 长期状态、适应、主动性与安全边界 |
| 学习记录 | Chapter 01—167 已 Closed，第 168–189 章通过 CPU 验证，Episode 06/07/08/09/11 已 Closed，Episode 10、12、13、14、15、16 和 17 保持 Open | Episode 10 的整图编译、长生成分歧与实拍双目标遮挡恢复 |
