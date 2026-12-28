# LifeAI.jl test suite

Ripple 原生推理的独立官方 PyTorch oracle 测试位于 `test/ripple/test_ripple.jl`，
已纳入 `runtests.jl`。CUDA 验证入口为 `scripts/verify_ripple_cuda.jl`；
也已纳入 `LIFEAI_TEST_CUDA=true` 的主测试入口。
运行方式与验证范围见 [Ripple 说明](../notes/ripple.md)。

测试目录与 `notes/episodes/` 使用相同的 Episode / Chapter 层级。一个 Chapter
产生的测试与冻结 fixture 放在同名目录中，因此可以从研发记录直接定位到验收证据：

```text
test/
├── runtests.jl
├── runtests_qwen3_vl.jl            # Episode 09、10 共享入口
├── support/                       # 跨 Chapter 复用的测试构造器与资产定位工具
└── episodes/
    ├── episode01_transformer_and_training_foundations/
    │   ├── chapter01_transformer/
    │   └── ...
    ├── episode06_qwen3_moe_and_model_expansion/
    │   ├── chapter24_qwen3_moe_architecture/
    │   ├── chapter25_qwen3_moe_gpu_offload/
    │   ├── chapter26_qwen3_moe_expert_cache/
    │   ├── chapter27_qwen3_moe_layer_balanced_cache/
    │   ├── chapter28_qwen3_moe_scattered_cache/
    │   ├── chapter29_qwen3_moe_scattered_reuse/
    │   ├── chapter30_qwen3_moe_async_miss_pipeline/
    │   ├── chapter31_qwen3_moe_read_worker_sweep/
    │   ├── chapter32_qwen3_moe_coalesced_reads/
    │   ├── chapter33_qwen3_moe_decode_copy_elision/
    │   ├── chapter34_qwen3_moe_read_buffer_reuse/
    │   ├── chapter35_qwen3_moe_host_buffer_reuse/
    │   └── chapter41_qwen3_moe_grouped_scattered/
    ├── episode07_agent_closed_loop/
    │   ├── chapter36_qwen3_tools_chat_template/
    │   ├── chapter37_qwen3_task_quality/
    │   ├── chapter38_qwen3_tool_task_success/
    │   └── chapter39_persistent_semantic_memory/
    ├── episode08_environment_action_loop/
    │   ├── chapter40_deterministic_gridworld/
    │   ├── chapter42_environment_event_memory/
    │   ├── chapter150_adapter_action_safety/
    │   ├── chapter220_gridworld_memory_routes/
    │   ├── chapter221_gridworld_exploration/
    │   ├── chapter222_gridworld_revisits/
    │   ├── chapter223_gridworld_transfer/
    │   ├── chapter224_gridworld_guidance/
    │   ├── chapter225_gridworld_lookahead/
    │   ├── chapter226_gridworld_retries/
    │   ├── chapter227_gridworld_detour/
    │   ├── chapter228_gridworld_tradeoff/
    │   ├── chapter229_gridworld_scout/
    │   ├── chapter230_gridworld_bounds/
    │   ├── chapter231_gridworld_interior/
    │   └── chapter232_gridworld_route_profile/
    ├── episode09_qwen3_vl_multimodal_perception/
    │   ├── chapter43_qwen3_vl_vision_architecture/
    │   ├── chapter44_qwen3_vl_multimodal_prefill/
    │   └── chapter45_qwen3_vl_dynamic_decode/
    ├── episode10_qwen3_vl_efficient_generation/
    │   ├── chapter46_qwen3_vl_static_cache/
    │   └── ...
    ├── episode11_embodied_multimodal_agent/
    ├── episode12_vision_transformers/
    │   └── chapter171_vision_transformer/
    ├── episode13_latent_models/
    │   ├── chapter172_autoencoders/
    │   └── chapter173_vector_quantization/
    ├── episode14_diffusion_models/
    │   ├── chapter174_ddpm/
    │   ├── chapter175_unet/
    │   ├── chapter176_dit/
    │   └── chapter177_diffusion_pipeline/
    ├── episode15_text_to_image/
    │   ├── chapter178_cross_attention/
    │   ├── chapter179_clip/
    │   ├── chapter180_text_dit/
    │   └── chapter181_text_to_image/
    ├── episode16_stable_diffusion/
    │   ├── chapter182_image_caption/
    │   ├── chapter183_text_unet/
    │   ├── chapter184_latent_diffusion/
    │   └── chapter185_training/
    └── episode17_pretrained_sd/
        ├── chapter186_weights/
        ├── chapter187_inference/
        ├── chapter188_lora/
        └── chapter189_pipeline/
```

## Chapter 索引

| Episode | Chapter | 主要测试内容 |
| --- | --- | --- |
| 01 | 01 | manual attention、MHA、RoPE、TransformerBlock |
| 01 | 02 | GPT、Tokenizer、DatasetLoader、训练、KV cache、XLA cache |
| 01 | 03 | 可复现训练、评估、checkpoint 与断点续训 |
| 01 | 04 | RMSNorm、SwiGLU、tied embedding 与现代 GPT 配置 |
| 01 | 05 | versioned tokenizer、中文数据管线、随机 UTF-8 与 XLA |
| 02 | 06 | Qwen3 GQA、QK-Norm 与 XLA |
| 02 | 07 | Hugging Face config、safetensors、权重映射与 XLA |
| 02 | 08 | Qwen3 tokenizer、chat/text generation 与 XLA |
| 02 | 09 | sampling、长位置 RoPE、cache correctness 与推理 fidelity |
| 03 | 10 | GPT-2 架构、Hugging Face parity 与 XLA |
| 03 | 11 | Qwen3 dense family contract 与 XLA |
| 03 | 12 | dense family 真实权重 parity |
| 03 | 13 | 8B/14B/32B streamed parity |
| 04 | 14 | native BF16 mixed-precision compute |
| 04 | 15 | BF16 CUDA/XLA acceleration |
| 04 | 16 | XLA decode、INT8/INT4 与量化 round-trip |
| 04 | 17 | calibrated INT4 与预算化混合精度 |
| 04 | 18 | activation-aware INT4 calibration |
| 05 | 19 | Qwen3-8B CUDA 日常部署 |
| 05 | 20 | Qwen3-8B XLA single-residency 部署 |
| 05 | 21 | XLA resident HTTP service |
| 05 | 22 | Qwen3 Embedding 与 exact semantic memory |
| 05 | 23 | XLA device-resident sampling |
| 06 | 24 | Qwen3 MoE router、Float32/BF16 streaming、CPU/XLA/CUDA sparse dispatch、真实资产与 30B parity |
| 06 | 25 | 30B-A3B resident/offload 内存预算、全局→活跃 expert 路由映射与 GPU session contract |
| 06 | 26 | byte-budgeted device expert LRU、跨请求命中、显式清空与真实 30B I/O/latency 证据 |
| 06 | 27 | scan-resistant layer-balanced LRU、运行时预算重配与自然文本 cache sweep |
| 06 | 28 | CUDA scattered pointer-table dispatch、active tensor materialization/GC 消除 |
| 06 | 29 | scattered pointer-table/workspace 有界复用、cache clear 失效与长期命中生命周期 |
| 06 | 30 | bounded parallel safetensors reads、CUDA pinned async upload 与真实 30B miss benchmark |
| 06 | 31 | 1/2/4/8 reader sweep、storage/page-cache I/O 证据与自适应 worker 上限 |
| 06 | 32 | safetensors 严格相邻批量读取、三种 expert read mode 与负性能结果契约 |
| 06 | 33 | 多维 safetensors decode ownership、copy-elision 分配机制与真实 30B 结果契约 |
| 06 | 34 | per-reader raw buffer pool、ownership/失败归还与真实 30B 同进程 A/B 契约 |
| 06 | 35 | in-place decode、pageable host matrix pool、异常归还与真实 30B A/B 契约 |
| 06 | 41 | grouped-scattered expert pointer tables、BF16 WMMA dispatch 与 exact 真实 30B 三路结果契约 |
| 07 | 36 | Qwen3 tools chat template parity、沙箱化工具与可 replay tool loop |
| 07 | 37 | MMLU/GSM8K 冻结任务、机械抽取、accuracy/Wilson 与真实质量基线 |
| 07 | 38 | 算术工具、三臂 GSM8K 任务成功率与配对 McNemar |
| 07 | 39 | append-only memory journal、fresh load、exact retrieval context 与三臂任务契约 |
| 08 | 40 | observation/action/transition、GridWorld safety、BFS oracle、反馈对照与完整 replay |
| 08 | 42 | clean environment-event 显式写回、authoritative-spec 准入、fresh-load exact-spec retrieval、token-matched 三臂与 tokenizer-only replay |
| 08 | 220 | [已验证路线与预算边界](episodes/episode08_environment_action_loop/chapter220_gridworld_memory_routes/test_gridworld_memory_routes.jl)、[路线拼接和动作出处](episodes/episode08_environment_action_loop/chapter42_environment_event_memory/test_environment_event_memory.jl) |
| 08 | 221 | [局部探索、折返、不可达判断与观察一致性](episodes/episode08_environment_action_loop/chapter221_gridworld_exploration/test_gridworld_exploration.jl) |
| 08 | 222 | [探索记忆写入、审计核验和只读复访](episodes/episode08_environment_action_loop/chapter222_gridworld_revisits/test_gridworld_revisits.jl) |
| 08 | 223 | [跨任务路段拼接、来源核验、按需探索与预算不足时停止](episodes/episode08_environment_action_loop/chapter223_gridworld_transfer/test_gridworld_transfer.jl) |
| 08 | 224 | [历史出口观测、未知区域、绕路反例与步数预算](episodes/episode08_environment_action_loop/chapter224_gridworld_guidance/test_gridworld_guidance.jl) |
| 08 | 225 | [前瞻规划、成对隐藏地图、模拟器派发与预算约束](episodes/episode08_environment_action_loop/chapter225_gridworld_lookahead/test_gridworld_lookahead.jl) |
| 08 | 226 | [失败观测、重试次数、单次预算与逐次审计](episodes/episode08_environment_action_loop/chapter226_gridworld_retries/test_gridworld_retries.jl) |
| 08 | 227 | [乐观最短路、已知墙体、重试与大坐标回放](episodes/episode08_environment_action_loop/chapter227_gridworld_detour/test_gridworld_detour.jl) |
| 08 | 228 | [未知格代价、已知通道、逐层规划与重试反例](episodes/episode08_environment_action_loop/chapter228_gridworld_tradeoff/test_gridworld_tradeoff.jl) |
| 08 | 229 | [重试前探路、剩余动作、必经未知格与策略切换](episodes/episode08_environment_action_loop/chapter229_gridworld_scout/test_gridworld_scout.jl) |
| 08 | 230 | [公开尺寸、观测一致性、越界路线与重启判断](episodes/episode08_environment_action_loop/chapter230_gridworld_bounds/test_gridworld_bounds.jl) |
| 08 | 231 | [已确认范围、外绕下界、失败回退与重试反例](episodes/episode08_environment_action_loop/chapter231_gridworld_interior/test_gridworld_interior.jl) |
| 08 | 232 | [最短路分层、必经格、计数饱和与稀疏搜索](episodes/episode08_environment_action_loop/chapter232_gridworld_route_profile/test_gridworld_route_profile.jl) |
| 09 | 43 | Qwen3-VL checkpoint/vision architecture、raw processor 与真实 vision parity |
| 09 | 44 | content-list chat、placeholder、mRoPE、DeepStack 与 decoder prefill |
| 09 | 45 | dynamic K/V、cached decode、单图 greedy generation、HF DynamicCache oracle 与独立 attention projection width |
| 10 | 46 | bounded static K/V、fixed storage identity、overflow/reset 与 dynamic/static parity |
| 10 | 47 | static decode stage runner 数值透明性/顺序完整性、pinned HF long-oracle fail-closed contract 与长生成 profile 骨架 |
| 10 | 145 | static BF16 参数替换后的 pack/Ready 失效、reset/re-prefill 与新 cache 的 logits/KV exact、同参数复用及失败前状态保护 |
| 10 | 146 | CUDA live cache 工作区独立性、同 cache reset、owner 回收后保留输出的生命周期 |
| 10 | 147 | 高层显式 cache 复用、Float32/BF16 请求对照、零生成/EOS 与准备失败时保留旧请求 |
| 10 | 148 | 独立采样 oracle、固定 uniform/RNG、dynamic/static/reuse 与 raw 入口失败原子性 |
| 10 | 149 | 多图顺序/geometry、Float32/BF16 raw 生成、dynamic/static/reuse、精确上下文预算、坏图保留旧 cache，以及 BF16 context GEMM 步长/动态形状 GPU 回归 |
| 10 | 151–152、157–170 | 视频容器与抽帧、批量缓存、逐会话生成上限和停止词元、采样回放、视觉特征复用、定位与逐帧跟踪 |
| 10 | 190 | 混合贪心与采样、随机数位置、逐词元回调、提前停止与异常后的缓存复用 |
| 10 | 191 | UTF-8 增量解码、分列文本回调、截断与错误处理、提前停止 |
| 10 | 192 | 词元内与跨词元停止词、重叠匹配、分列覆盖、流式输出和缓存复用 |
| 10 | 193 | 重复惩罚、历史窗口、提示词范围、批量填充隔离和独立采样对照 |
| 10 | 194 | 原始模型对数概率、逐列候选数、稳定排序、停止词和缓存复用对照 |
| 10 | 195 | min-p 与 top-k/top-p 的顺序、同分保留、逐列覆盖、缓存复用和预校验 |
| 10 | 196 | 逐列频次与出现惩罚、提示词和窗口计数、共享缓冲区与采样记录隔离 |
| 10 | 197 | 候选词元与偏置的逐列继承、词表编号、缓存复用、回调修改隔离和零预算校验 |
| 10 | 198 | 多词元候选的分支、批量独立进度、完整标签停止、流式收尾、缓存复用和参数校验 |
| 10 | 199 | 全词表候选打分、共享前缀、长短标签并列、图像与视频特征复用。文本、部署和评测对照见第 9、10、19、37 章 |
| 10 | 200 | 视觉静态缓存的分支隔离、容量边界与媒体复用。末位投影和提示词一致性见第 9 章，MoE 卸载会话打分见第 25 章 |
| 10 | 201 | 图像、视频和词元提示词的跨轮复用、分支隔离与 mRoPE 边界。静态缓存有效区见第 2 章，文本复用见第 9、10 章，BF16 会话隔离见第 19 章，BF16 XLA 分块预填充见第 20 章 |
| 10 | 202 | 视觉候选前 K 名与全量排序对照、分支剪枝和缓存隔离。文本见第 9、10 章，BF16 见第 19 章，MoE 提示词复用见第 25 章。另有[独立压力测试](episodes/episode10_qwen3_vl_efficient_generation/chapter202_qwen3_top_continuations/stress_top_continuations.jl) |
| 10 | 203 | 图像与视频候选的去重、并列、分差阈值和多提示词一致性。缓存容量与 XLA 见第 2 章，文本见第 9、10 章，BF16 和 MoE 见第 19、25 章。另有[多提示词压力测试](episodes/episode10_qwen3_vl_efficient_generation/chapter203_qwen3_continuation_decisions/stress_continuation_decisions.jl) |
| 10 | 204 | 在图像、视频和批量生成之间共用候选，核对打分、缓存与游标隔离。文本见第 9、10 章，BF16 和 MoE 见第 19、25 章。另有[候选打分](episodes/episode10_qwen3_vl_efficient_generation/chapter204_qwen3_candidate_reuse/stress_candidate_reuse.jl)和[生成约束](episodes/episode10_qwen3_vl_efficient_generation/chapter204_qwen3_candidate_reuse/stress_candidate_constraints.jl)两套压力测试 |
| 10 | 205 | 去重后取前 K 名，核对首次出现的下标、并列和预检失败。文本见第 9、10 章，BF16、MoE 和视觉分别见第 19、25 和 204 章。另有[穷举对照](episodes/episode10_qwen3_vl_efficient_generation/chapter205_qwen3_distinct_top/stress_distinct_top.jl)和[单词元内存检查](episodes/episode10_qwen3_vl_efficient_generation/chapter205_qwen3_distinct_top/stress_single_token_top.jl) |
| 10 | 206 | 多提示词预检、排序复用、重复输入与输出独立性。文本见第 9、10 章，BF16、MoE 和视觉分别见第 19、25 和 204 章。另有[逐条对照压力测试](episodes/episode10_qwen3_vl_efficient_generation/chapter206_qwen3_prompt_batch/stress_prompt_batch.jl) |
| 10 | 207 | 候选分布的去重、首选下标、温度和独立批处理见[第 9 章接口测试](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_distribution.jl)。另有[高精度对照及内存检查](episodes/episode10_qwen3_vl_efficient_generation/chapter207_qwen3_continuation_distribution/stress_continuation_distribution.jl) |
| 10 | 208 | [候选覆盖率与答题质量](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_quality.jl)、[MMLU 参考分数和 JSONL 复算](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_score_replay.jl)、[NLL 与 Brier 高精度对照](episodes/episode10_qwen3_vl_efficient_generation/chapter208_qwen3_continuation_quality/stress_continuation_quality.jl) |
| 10 | 209 | [温度校准、并列选择与分数复用](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_calibration.jl)、[MMLU 分集及交叉重复检查](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_calibration.jl)、[极端分数和随机批次对照](episodes/episode10_qwen3_vl_efficient_generation/chapter209_qwen3_continuation_calibration/stress_continuation_calibration.jl) |
| 10 | 210 | [预测集合与有限样本边界](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_sets.jl)、[MMLU 集合大小分布和逐题导出](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_prediction_sets.jl)、[留一覆盖率及高精度对照](episodes/episode10_qwen3_vl_efficient_generation/chapter210_qwen3_continuation_sets/stress_continuation_sets.jl) |
| 10 | 211 | [分组校准和逐题统计](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_splits.jl)、[MMLU 分组及 CSV 和 JSONL 导出](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_splits.jl)、[逐组复算与大量分组压力测试](episodes/episode10_qwen3_vl_efficient_generation/chapter211_qwen3_continuation_splits/stress_continuation_splits.jl) |
| 10 | 212 | [多档覆盖率与候选数量](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_curve.jl)、[MMLU 曲线、CSV 和 HTML 导出](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_coverage_curve.jl)、[逐点独立复算和密集网格](episodes/episode10_qwen3_vl_efficient_generation/chapter212_qwen3_continuation_curve/stress_continuation_curve.jl) |
| 10 | 213 | [分差校准、拒答与批量推理](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_margin.jl)、[校准与留出题隔离、五组轮换与报告导出](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_margin_policy.jl)、[逐门槛穷举对照与浮点边界](episodes/episode10_qwen3_vl_efficient_generation/chapter213_qwen3_continuation_margin/stress_continuation_margin.jl) |
| 10 | 214 | [独立审核与推理拒答](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_margin_audit.jl)、[三份题集隔离、审核前后对照与导出](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_margin_audit.jl)、[精确二项上界与覆盖率检验](episodes/episode10_qwen3_vl_efficient_generation/chapter214_qwen3_margin_audit/stress_margin_audit.jl) |
| 10 | 215 | [作答、候选与人工复核](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_triage.jl)、[四组题集隔离与报告导出](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_triage.jl)、[组合规则与分步校准对照](episodes/episode10_qwen3_vl_efficient_generation/chapter215_qwen3_continuation_triage/stress_continuation_triage.jl) |
| 10 | 216 | [提示审核与推理](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_continuation_shortlist_audit.jl)、[五组隔离与提示导出](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_shortlist_audit.jl)、[遗漏率上界和展示条件](episodes/episode10_qwen3_vl_efficient_generation/chapter216_qwen3_shortlist_audit/stress_shortlist_audit.jl) |
| 10 | 217 | [样本量与实际审核](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_shortlist_planning.jl)、[规划参数和报告导出](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_plan_shortlist_audit.jl)、[二项尾概率与最小样本量](episodes/episode10_qwen3_vl_efficient_generation/chapter217_qwen3_shortlist_planning/stress_shortlist_planning.jl) |
| 10 | 218 | [先导展示率与最少题数](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_shortlist_planning.jl)、[冻结数据回放](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_mmlu_shortlist_audit.jl)、[有理数枚举与覆盖率](episodes/episode10_qwen3_vl_efficient_generation/chapter218_qwen3_shortlist_pilot/stress_shortlist_pilot.jl) |
| 10 | 219 | [固定题数与遗漏上限](episodes/episode02_qwen3_end_to_end_parity/chapter09_qwen3_sampling_performance/test_shortlist_budget.jl)、[离线报告与命令行](episodes/episode07_agent_closed_loop/chapter37_qwen3_task_quality/test_plan_shortlist_audit.jl)、[精确枚举双重上限](episodes/episode10_qwen3_vl_efficient_generation/chapter219_qwen3_shortlist_budget/stress_shortlist_budget.jl) |
| 12 | 171 | ViT 分块、逐头注意力数值对照、位置插值、分类与反向传播 |
| 13 | 172 | AE 和 VAE 的向量及空间表示、高斯重参数化、KL、随机状态、重建项与训练梯度 |
| 13 | 173 | 码本最近邻分块、重复编号梯度、直通估计、VQ-VAE 离散编解码与训练 |
| 14 | 174 | 逐样本加噪、三种预测目标、加权损失、DDPM 后验与 DDIM 跳步采样 |
| 14 | 175 | U-Net 多级分辨率、时间调制、跳跃连接、梯度和参数更新 |
| 14 | 176 | DiT 的双向图块注意力、adaLN-Zero、类别及空条件、参考矩阵和梯度 |
| 14 | 177 | 时间编码、图块还原、Lux 状态、无分类器引导、像素与 VAE 潜空间采样 |
| 15 | 178 | 不同序列长度与宽度的多头交叉注意力、填充掩码、数值对照和梯度 |
| 15 | 179 | CLIP 双塔、归一化、双向检索、因果遮罩、对比损失与参数更新 |
| 15 | 180 | TextDiT 的图块与文本交互、批次隔离、手算注意力和梯度 |
| 15 | 181 | 分词、联合梯度、正负提示词引导、采样重放、VAE 潜变量反标准化和解码 |
| 16 | 182 | 本地 JSONL 与路径校验、JPEG 和 PNG、中心裁剪、透明背景及批次重放 |
| 16 | 183 | 文本条件 U-Net、多尺度交叉注意力、瓶颈自注意力和梯度 |
| 16 | 184 | 冻结后验和文本缓存、流式统计、后验采样、条件丢弃和引导解码 |
| 16 | 185 | 三阶段训练、单样本尾批、随机数重放、继续训练、重载权重与文生图 |
| 17 | 186 | 固定 SD 1.5 快照、分片下载、完整性检查与单张量读取 |
| 17 | 187 | 推理会话、设备约束、进程错误处理与 RGB 数据布局 |
| 17 | 188 | 图文批次暂存、LoRA 矩阵方向、梯度与可选 CUDA 验证 |
| 17 | 189 | 命令行、真实管线微调、卸载与跨进程重载 |

`fixtures/` 只存在于拥有该证据的 Chapter 目录中。跨 Chapter 复用 fixture 时，
测试显式引用其原始 Chapter，不复制第二份数据。`support/` 只存放无独立产品能力
归属的构造器和定位工具。

## 运行

默认离线测试：

```bash
julia --project=. test/runtests.jl
```

第 186–189 章默认使用 Julia 在离线环境中测试。可选的后端单测使用小型随机 Diffusers 模型。完整验证需先按[预训练模型教程](../notes/episodes/episode17_pretrained_sd/README.md)安装 Python 环境并获取本地快照。指定 `LIFEAI_SD15_DEVICE=cuda` 时要求有可用的 CUDA 显卡。

```bash
julia --project=. -e 'foreach(include, ARGS)' test/episodes/episode17_pretrained_sd/chapter*/test_*.jl
export LIFEAI_SD15_PYTHON="$PWD/artifacts/sd15/env/bin/python"
HF_HUB_OFFLINE=1 OMP_NUM_THREADS=1 "$LIFEAI_SD15_PYTHON" -m unittest discover -s scripts/sd15 -v
LIFEAI_SD15_MODEL_DIR="$PWD/artifacts/sd15/base" LIFEAI_SD15_TEST_BACKEND=true \
  julia --project=. -e 'foreach(include, ARGS)' test/episodes/episode17_pretrained_sd/chapter*/test_*.jl
```

第 182–185 章的测试会在临时目录写入小型图文数据，不联网。另可按[真实照片实验](../notes/episodes/episode16_stable_diffusion/README.md)运行完整训练。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. -e 'foreach(include, ARGS)' test/episodes/episode16_stable_diffusion/chapter*/test_*.jl
```

第 178–181 章的文生图组件测试全部使用合成数据，可在 CPU 上运行。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. -e 'foreach(include, ARGS)' test/episodes/episode15_text_to_image/chapter*/test_*.jl
```

在同一个 Julia 进程中运行第 174–177 章的扩散模型测试。

```bash
OPENBLAS_NUM_THREADS=1 julia --project=. -e 'foreach(include, ARGS)' test/episodes/episode14_diffusion_models/chapter*/test_*.jl
```

可单独运行第 172–173 章的连续和离散潜变量测试，使用 CPU 和合成输入。

```bash
julia --project=. test/episodes/episode13_latent_models/chapter172_autoencoders/test_autoencoders.jl
julia --project=. test/episodes/episode13_latent_models/chapter173_vector_quantization/test_vector_quantization.jl
```

可单独运行第 171 章的通用 Vision Transformer 测试，无需权重或外部图片。

```bash
julia --project=. test/episodes/episode12_vision_transformers/chapter171_vision_transformer/test_vision_transformer.jl
```

第 169、190–204 章使用前面章节的视觉塔与解码器测试数据。可从仓库根目录按依赖顺序运行 Episode 09 和 10，主测试入口也会执行同一文件。没有指定 `LIFEAI_QWEN3_VL_2B_MODEL_DIR` 时跳过真实权重验证。另可用[混合批量 CPU 示例](../examples/qwen3_vl_mixed_batch.jl)对照提前停止前后的真实采样记录，核对每列的文本片段和最终回答。在模型目录参数后加 `--stop-strings` 可检查词元内和跨词元匹配。[重复惩罚示例](../examples/qwen3_vl_repetition.jl)让两个会话使用相同的问题和随机数，只对第二列启用惩罚。

```bash
julia --project=. test/runtests_qwen3_vl.jl
```

也可单独验证视频预处理、流式跟踪和语义检索，无需模型权重。最后一条命令用 Python 3 标准库生成独立的逐帧参考结果。

```bash
julia --project=. test/episodes/episode10_qwen3_vl_efficient_generation/chapter168_qwen3_vl_video_preprocessing/test_qwen3_vl_video_preprocessing.jl
julia --project=. test/test_semantic_memory_ranking.jl
julia --project=. test/episodes/episode10_qwen3_vl_efficient_generation/chapter170_qwen3_vl_real_tracking/test_qwen3_vl_real_tracking.jl
julia --project=. scripts/replay_qwen3_vl_real_tracking.jl --check-python
```

Python 离线测试覆盖 Ripple 上下文长度、Flint 推理记录和 Qwen3-VL 的长序列、跟踪及实拍框重放。CI 在独立虚拟环境安装 NumPy 2.3.5，测试本身无需联网。

```bash
python3 -m unittest discover -s test -p 'test_*.py'
python3 -m unittest discover -s scripts -p 'test_*.py'
```

启用 Reactant/XLA 专项：

```bash
LIFEAI_TEST_XLA=true julia --project=. test/runtests.jl
```

启用 CUDA sparse accelerator 专项：

```bash
LIFEAI_TEST_CUDA=true julia --project=. test/runtests.jl
```

`runtests.jl` 的 testset 输出同样按 Episode / Chapter 分组；真实权重 integration
仍由各 Chapter 原有的显式环境变量控制，默认测试不会联网。
