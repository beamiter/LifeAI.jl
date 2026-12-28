const LIFEAI_TEST_STARTED = time_ns()
const LIFEAI_TEST_PROGRESS = get(ENV,"LIFEAI_TEST_PROGRESS","false") == "true"

if LIFEAI_TEST_PROGRESS
    println(stderr, "[LifeAI tests] Loading dependencies with Julia ",VERSION,
        ", LLVM ",Base.libllvm_version,", CPU ",Sys.CPU_NAME,
        ", threads ",Threads.nthreads(),", optimization level ",Base.JLOptions().opt_level)
    flush(stderr)
end

using Test
using Random
using Lux
import LifeAI
using LifeAI: MultiHeadAttention, manual_scaled_dot_product_attention, batched_scaled_dot_product_attention,
    RoPE, apply_rope, TransformerBlock, GPTModel

const LIFEAI_TEST_ROOT = @__DIR__
const LIFEAI_REPO_ROOT = dirname(LIFEAI_TEST_ROOT)
const LIFEAI_TEST_SUPPORT = joinpath(LIFEAI_TEST_ROOT, "support")
const LIFEAI_TEST_EPISODES = joinpath(LIFEAI_TEST_ROOT, "episodes")

# Flush each boundary before entering a new file. The last completed
# testset alone cannot identify a file interrupted during compilation.
function lifeai_test_path(parts...)
    path = joinpath(LIFEAI_TEST_ROOT, parts...)
    if LIFEAI_TEST_PROGRESS
        elapsed = round((time_ns()-LIFEAI_TEST_STARTED)/1e9; digits=1)
        peak = round(Int, Sys.maxrss() / 2^20)
        flush(stdout)
        println(stderr, "[LifeAI tests] ",elapsed," s, peak RSS ",peak,
            " MiB, starting ",relpath(path,LIFEAI_TEST_ROOT))
        flush(stderr)
    end
    return path
end

include(joinpath(LIFEAI_TEST_SUPPORT, "repository_test_assets.jl"))
include(lifeai_test_path("test_diffusion_sampling.jl"))
include(lifeai_test_path("test_sampling_core.jl"))
include(lifeai_test_path("test_memory_core.jl"))
include(lifeai_test_path("test_semantic_memory_ranking.jl"))
include(lifeai_test_path("test_qwen3_xla_chat.jl"))
include(lifeai_test_path("test_qwen3_xla_client_limits.jl"))
include(lifeai_test_path("test_flint_io.jl"))
include(lifeai_test_path("test_inkling2_mini.jl"))
include(lifeai_test_path("test_bf16_storage.jl"))
include(lifeai_test_path("test_flint_quantization.jl"))
include(lifeai_test_path("test_flint_streaming.jl"))
include(lifeai_test_path("test_flint_prefill_chunks.jl"))
include(lifeai_test_path("test_flint_decode_optimized.jl"))
include(lifeai_test_path("test_flint_routing.jl"))
include(lifeai_test_path("test_flint_kv_decode.jl"))
include(lifeai_test_path("test_flint_server.jl"))
include(lifeai_test_path("test_flint_cli.jl"))
include(lifeai_test_path("test_flint_device_quantization.jl"))
include(lifeai_test_path("test_flint_bf16_device_quantization.jl"))
include(lifeai_test_path("test_nvfp4.jl"))
include(lifeai_test_path("flint", "test_flint.jl"))
include(lifeai_test_path("ripple", "test_ripple.jl"))
include(lifeai_test_path("ripple", "test_ripple_offload.jl"))
include(lifeai_test_path("ripple", "test_ripple_device_reader.jl"))
include(lifeai_test_path("ripple", "test_ripple_int4_gemv.jl"))
include(lifeai_test_path("ripple", "test_ripple_tensor_parallel.jl"))
include(lifeai_test_path("ripple", "test_ripple_prefix.jl"))
include(lifeai_test_path("ripple", "test_ripple_jobs.jl"))
include(lifeai_test_path("ripple", "test_ripple_http_admission.jl"))
include(lifeai_test_path("ripple", "test_ripple_streaming_and_tools.jl"))

chapter_test(episode, chapter, filename) =
    lifeai_test_path("episodes", episode, chapter, filename)

@testset "Episode 01 — Transformer and training foundations" begin
    @testset "Chapter 01 — Transformer foundations" begin
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter01_transformer", "test_manual_attention.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter01_transformer", "test_mha.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter01_transformer", "test_rope.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter01_transformer", "test_transformer.jl"))
    end

    @testset "Chapter 02 — GPT, XLA, and KV cache" begin
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter02_gpt_xla_kv_cache", "test_gpt.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter02_gpt_xla_kv_cache", "test_tokenizer.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter02_gpt_xla_kv_cache", "test_dataset.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter02_gpt_xla_kv_cache", "test_train_gpt.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter02_gpt_xla_kv_cache", "test_kv_cache.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter02_gpt_xla_kv_cache", "test_static_prefix.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter02_gpt_xla_kv_cache", "test_bounded_static_cache.jl"))
    end

    @testset "Chapter 03 — Reproducible training" begin
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter03_reproducible_training", "test_reproducible_training.jl"))
    end

    @testset "Chapter 04 — Model modernization" begin
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter04_model_modernization", "test_modern_gpt_components.jl"))
    end

    @testset "Chapter 05 — Tokenizer and data pipeline" begin
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter05_tokenizer_data_pipeline", "test_tokenizer_data_pipeline.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter05_tokenizer_data_pipeline", "test_tokenizer_integration_matrix.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter05_tokenizer_data_pipeline", "test_tokenizer_random_utf8.jl"))
    end
end

@testset "Episode 02 — Qwen3 end-to-end parity" begin
    @testset "Chapter 06 — GQA and QK-Norm" begin
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter06_gqa_qwen3_parity", "test_qwen3_gqa_qknorm.jl"))
    end

    @testset "Chapter 07 — HuggingFace weight loading" begin
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter07_hf_weight_loading", "test_qwen3_hf_weight_loading.jl"))
    end

    @testset "Chapter 08 — Tokenizer and text parity" begin
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter08_hf_tokenizer_text_parity", "test_qwen3_tokenizer_text_generation.jl"))
    end

    @testset "Chapter 09 — Sampling and inference" begin
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_qwen3_sampling_inference.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_hf_continuations.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_prefill_tail.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_reusable_scoring.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_top_continuations.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_distinct_top_continuations.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_decisions.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_candidate_constraints.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_candidate_reuse.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_prompt_batch.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_distribution.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_quality.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_calibration.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_sets.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_splits.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_curve.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_margin.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_margin_audit.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_triage.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_continuation_shortlist_audit.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_shortlist_planning.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter09_qwen3_sampling_performance", "test_shortlist_budget.jl"))
    end
end

@testset "Episode 03 — Model family and large weights" begin
    @testset "Chapter 10 — GPT-2 parity" begin
        include(chapter_test("episode03_model_family_and_large_weights", "chapter10_gpt2_hf_parity", "test_gpt2_hf_parity.jl"))
    end

    @testset "Chapter 11 — Qwen3 dense family" begin
        include(chapter_test("episode03_model_family_and_large_weights", "chapter11_qwen3_dense_family", "test_qwen3_dense_family.jl"))
    end

    @testset "Chapter 12 — Dense real weights" begin
        include(chapter_test("episode03_model_family_and_large_weights", "chapter12_qwen3_dense_real_weights", "test_qwen3_dense_real_weights.jl"))
    end

    @testset "Chapter 13 — Streamed large weights" begin
        include(chapter_test("episode03_model_family_and_large_weights", "chapter13_qwen3_streamed_large_weights", "test_qwen3_streamed_large_weights.jl"))
    end
end

@testset "Episode 04 — Efficient inference and quantization" begin
    @testset "Chapter 14 — Native BF16 compute" begin
        include(chapter_test("episode04_efficient_inference_and_quantization", "chapter14_qwen3_bf16_compute", "test_qwen3_bf16_compute.jl"))
    end

    @testset "Chapter 15 — BF16 acceleration" begin
        include(chapter_test("episode04_efficient_inference_and_quantization", "chapter15_qwen3_bf16_accel", "test_qwen3_bf16_acceleration.jl"))
    end

    @testset "Chapter 16 — XLA decode and quantization" begin
        include(chapter_test("episode04_efficient_inference_and_quantization", "chapter16_qwen3_xla_decode_quant", "test_qwen3_xla_decode_quantization.jl"))
    end

    @testset "Chapter 17 — Calibrated INT4" begin
        include(chapter_test("episode04_efficient_inference_and_quantization", "chapter17_qwen3_calibrated_int4", "test_qwen3_calibrated_int4.jl"))
    end

    @testset "Chapter 18 — Activation calibration" begin
        include(chapter_test("episode04_efficient_inference_and_quantization", "chapter18_qwen3_activation_calibration", "test_qwen3_activation_aware_int4.jl"))
    end
end

@testset "Episode 05 — Deployment, memory, and sampling" begin
    @testset "Chapter 19 — CUDA deployment" begin
        include(chapter_test("episode05_deployment_memory_and_sampling", "chapter19_qwen3_8b_4090d_deployment", "test_qwen3_cuda_deployment.jl"))
    end

    @testset "Chapter 20 — XLA deployment" begin
        include(chapter_test("episode05_deployment_memory_and_sampling", "chapter20_qwen3_8b_xla_deployment", "test_qwen3_xla_deployment.jl"))
        include(chapter_test("episode05_deployment_memory_and_sampling", "chapter20_qwen3_8b_xla_deployment", "test_bf16_static_prefix.jl"))
    end

    @testset "Chapter 21 — Resident HTTP service" begin
        include(chapter_test("episode05_deployment_memory_and_sampling", "chapter21_qwen3_xla_resident_service", "test_qwen3_resident_http_service.jl"))
        include(lifeai_test_path("test_qwen3_xla_startup.jl"))
    end

    @testset "Chapter 22 — Embedding and semantic memory" begin
        include(chapter_test("episode05_deployment_memory_and_sampling", "chapter22_qwen3_embedding_memory", "test_qwen3_embedding_memory.jl"))
    end

    @testset "Chapter 23 — Device-resident sampling" begin
        include(chapter_test("episode05_deployment_memory_and_sampling", "chapter23_qwen3_xla_device_sampling", "test_qwen3_device_sampling.jl"))
    end
end

@testset "Episode 06 — Qwen3 MoE and model expansion" begin
    @testset "Chapter 24 — Qwen3 MoE architecture" begin
        chapter = "chapter24_qwen3_moe_architecture"
        episode = "episode06_qwen3_moe_and_model_expansion"
        include(chapter_test(episode, chapter, "qwen3_moe_router_test.jl"))
        include(chapter_test(episode, chapter, "qwen3_moe_expert_mixture_test.jl"))
        include(chapter_test(episode, chapter, "qwen3_moe_weight_loading_test.jl"))
        include(chapter_test(episode, chapter, "qwen3_moe_cached_decode_test.jl"))
        include(chapter_test(episode, chapter, "qwen3_moe_transformers_parity_test.jl"))
        include(chapter_test(episode, chapter, "qwen3_moe_real_checkpoint_contract_test.jl"))
        include(chapter_test(episode, chapter, "qwen3_moe_real_parity_contract_test.jl"))
        include(chapter_test(episode, chapter, "qwen3_moe_sparse_dispatch_test.jl"))
        include(chapter_test(episode, chapter, "qwen3_moe_device_sparse_dispatch_test.jl"))
    end

    @testset "Chapter 25 — Qwen3 MoE GPU offload" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter25_qwen3_moe_gpu_offload",
            "qwen3_moe_offload_contract_test.jl",
        ))
    end

    @testset "Chapter 26 — Qwen3 MoE expert cache" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter26_qwen3_moe_expert_cache",
            "qwen3_moe_expert_cache_contract_test.jl",
        ))
    end

    @testset "Chapter 27 — Qwen3 MoE layer-balanced cache" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter27_qwen3_moe_layer_balanced_cache",
            "qwen3_moe_layer_balanced_cache_test.jl",
        ))
    end

    @testset "Chapter 28 — Qwen3 MoE scattered cache" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter28_qwen3_moe_scattered_cache",
            "qwen3_moe_scattered_cache_test.jl",
        ))
    end

    @testset "Chapter 29 — Qwen3 MoE scattered reuse" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter29_qwen3_moe_scattered_reuse",
            "qwen3_moe_scattered_reuse_test.jl",
        ))
    end

    @testset "Chapter 30 — Qwen3 MoE async miss pipeline" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter30_qwen3_moe_async_miss_pipeline",
            "qwen3_moe_async_miss_pipeline_test.jl",
        ))
    end

    @testset "Chapter 31 — Qwen3 MoE read-worker sweep" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter31_qwen3_moe_read_worker_sweep",
            "qwen3_moe_read_worker_sweep_test.jl",
        ))
    end

    @testset "Chapter 32 — Qwen3 MoE coalesced reads" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter32_qwen3_moe_coalesced_reads",
            "qwen3_moe_coalesced_reads_test.jl",
        ))
    end

    @testset "Chapter 33 — Qwen3 MoE decode copy elision" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter33_qwen3_moe_decode_copy_elision",
            "qwen3_moe_decode_copy_elision_test.jl",
        ))
    end

    @testset "Chapter 34 — Qwen3 MoE read-buffer reuse" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter34_qwen3_moe_read_buffer_reuse",
            "qwen3_moe_read_buffer_reuse_test.jl",
        ))
    end

    @testset "Chapter 35 — Qwen3 MoE host-buffer reuse" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter35_qwen3_moe_host_buffer_reuse",
            "qwen3_moe_host_buffer_reuse_test.jl",
        ))
    end

    @testset "Chapter 41 — Qwen3 MoE grouped scattered dispatch" begin
        include(chapter_test(
            "episode06_qwen3_moe_and_model_expansion",
            "chapter41_qwen3_moe_grouped_scattered",
            "qwen3_moe_grouped_scattered_test.jl",
        ))
    end
end

@testset "Episode 07 — Agent closed loop" begin
    @testset "Chapter 36 — Tools chat template and tool loop" begin
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter36_qwen3_tools_chat_template",
            "test_qwen3_tools_chat_template.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter36_qwen3_tools_chat_template",
            "test_qwen3_agent_tools.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter36_qwen3_tools_chat_template",
            "test_qwen3_tool_loop_replay.jl",
        ))
    end

    @testset "Chapter 37 — Task quality evaluation" begin
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_qwen3_task_quality.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_score_replay.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_calibration.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_prediction_sets.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_splits.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_coverage_curve.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_margin_policy.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_margin_audit.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_triage.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_mmlu_shortlist_audit.jl",
        ))
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter37_qwen3_task_quality",
            "test_plan_shortlist_audit.jl",
        ))
    end

    @testset "Chapter 38 — Tool-loop task success" begin
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter38_qwen3_tool_task_success",
            "test_qwen3_tool_task_success.jl",
        ))
    end

    @testset "Chapter 39 — Persistent semantic memory" begin
        include(chapter_test(
            "episode07_agent_closed_loop",
            "chapter39_persistent_semantic_memory",
            "test_persistent_semantic_memory.jl",
        ))
    end
end

@testset "Episode 08 — Environment and action loop" begin
    @testset "Chapter 40 — Deterministic GridWorld" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter40_deterministic_gridworld",
            "test_deterministic_gridworld.jl",
        ))
    end

    @testset "Chapter 42 — Environment-event memory" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter42_environment_event_memory",
            "test_environment_event_memory.jl",
        ))
    end

    @testset "Chapter 150 — Adapter action safety contract" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter150_adapter_action_safety",
            "test_adapter_action_safety.jl",
        ))
    end

    @testset "Chapter 220 — Verified GridWorld memory routes" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter220_gridworld_memory_routes",
            "test_gridworld_memory_routes.jl",
        ))
    end

    @testset "Chapter 221 — Exploration from local GridWorld observations" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter221_gridworld_exploration",
            "test_gridworld_exploration.jl",
        ))
    end

    @testset "Chapter 222 — Verified exploration memory and revisits" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter222_gridworld_revisits",
            "test_gridworld_revisits.jl",
        ))
    end

    @testset "Chapter 223 — Transfer verified edges across GridWorld tasks" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter223_gridworld_transfer",
            "test_gridworld_transfer.jl",
        ))
    end

    @testset "Chapter 224 — Explore with verified local GridWorld observations" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter224_gridworld_guidance",
            "test_gridworld_guidance.jl",
        ))
    end

    @testset "Chapter 225 — Budget-aware lookahead on known open GridWorld cells" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter225_gridworld_lookahead",
            "test_gridworld_lookahead.jl",
        ))
    end

    @testset "Chapter 226 — Reuse failed GridWorld observations across bounded retries" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter226_gridworld_retries",
            "test_gridworld_retries.jl",
        ))
    end

    @testset "Chapter 227 — Optimistic shortest routes around observed walls" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter227_gridworld_detour",
            "test_gridworld_detour.jl",
        ))
    end

    @testset "Chapter 228 — Trade off GridWorld steps against unknown cells" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter228_gridworld_tradeoff",
            "test_gridworld_tradeoff.jl",
        ))
    end

    @testset "Chapter 229 — Observe restart bottlenecks with unused moves" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter229_gridworld_scout",
            "test_gridworld_scout.jl",
        ))
    end

    @testset "Chapter 230 — Public GridWorld dimensions" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter230_gridworld_bounds",
            "test_gridworld_bounds.jl",
        ))
    end

    @testset "Chapter 231 — Prefer routes inside the observed extent" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter231_gridworld_interior",
            "test_gridworld_interior.jl",
        ))
    end

    @testset "Chapter 232 — Optimistic shortest-route layers" begin
        include(chapter_test(
            "episode08_environment_action_loop",
            "chapter232_gridworld_route_profile",
            "test_gridworld_route_profile.jl",
        ))
    end
end

include(lifeai_test_path("runtests_qwen3_vl.jl"))

@testset "Episode 11 — Embodied multimodal agent loop" begin
    @testset "Chapter 153 — Embodied multimodal VLA safety loop" begin
        include(chapter_test(
            "episode11_embodied_multimodal_agent",
            "chapter153_embodied_vla_loop",
            "test_embodied_vla_loop.jl",
        ))
    end
    @testset "Chapter 154 — MuJoCo visual IPC adapter" begin
        include(chapter_test(
            "episode11_embodied_multimodal_agent",
            "chapter154_mujoco_visual_ipc",
            "test_mujoco_visual_ipc.jl",
        ))
    end
    include(lifeai_test_path("test_visual_grounding.jl"))
    include(lifeai_test_path("test_mujoco_visual_push.jl"))
end

@testset "Episode 12 — Vision Transformers" begin
    include(chapter_test(
        "episode12_vision_transformers",
        "chapter171_vision_transformer",
        "test_vision_transformer.jl",
    ))
end

@testset "Episode 13 — Latent models" begin
    include(chapter_test(
        "episode13_latent_models",
        "chapter172_autoencoders",
        "test_autoencoders.jl",
    ))
    include(chapter_test(
        "episode13_latent_models",
        "chapter173_vector_quantization",
        "test_vector_quantization.jl",
    ))
end

@testset "Episode 14 — Diffusion models" begin
    include(chapter_test("episode14_diffusion_models", "chapter174_ddpm", "test_ddpm.jl"))
    include(chapter_test("episode14_diffusion_models", "chapter175_unet", "test_unet.jl"))
    include(chapter_test("episode14_diffusion_models", "chapter176_dit", "test_dit.jl"))
    include(chapter_test(
        "episode14_diffusion_models",
        "chapter177_diffusion_pipeline",
        "test_diffusion_pipeline.jl",
    ))
end

@testset "Episode 15 — Text to image" begin
    include(chapter_test("episode15_text_to_image", "chapter178_cross_attention", "test_cross_attention.jl"))
    include(chapter_test("episode15_text_to_image", "chapter179_clip", "test_clip.jl"))
    include(chapter_test("episode15_text_to_image", "chapter180_text_dit", "test_text_dit.jl"))
    include(chapter_test("episode15_text_to_image", "chapter181_text_to_image", "test_text_to_image.jl"))
end

@testset "Episode 16 — Stable Diffusion" begin
    include(chapter_test("episode16_stable_diffusion", "chapter182_image_caption", "test_image_caption.jl"))
    include(chapter_test("episode16_stable_diffusion", "chapter183_text_unet", "test_text_unet.jl"))
    include(chapter_test("episode16_stable_diffusion", "chapter184_latent_diffusion", "test_latent_diffusion.jl"))
    include(chapter_test("episode16_stable_diffusion", "chapter185_training", "test_training.jl"))
end

@testset "Episode 17 — Pretrained Stable Diffusion 1.5" begin
    include(chapter_test("episode17_pretrained_sd", "chapter186_weights", "test_weights.jl"))
    include(chapter_test("episode17_pretrained_sd", "chapter187_inference", "test_inference.jl"))
    include(chapter_test("episode17_pretrained_sd", "chapter188_lora", "test_lora.jl"))
    include(chapter_test("episode17_pretrained_sd", "chapter189_pipeline", "test_pipeline.jl"))
end

if lowercase(get(ENV, "LIFEAI_TEST_XLA", "false")) in ("1", "true", "yes")
    @testset "Reactant/XLA episode extensions" begin
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter02_gpt_xla_kv_cache", "test_xla_kv_cache.jl"))
        include(chapter_test("episode01_transformer_and_training_foundations", "chapter05_tokenizer_data_pipeline", "test_tokenizer_xla.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter06_gqa_qwen3_parity", "test_qwen3_gqa_qknorm_xla.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter07_hf_weight_loading", "test_qwen3_hf_weight_loading_xla.jl"))
        include(chapter_test("episode02_qwen3_end_to_end_parity", "chapter08_hf_tokenizer_text_parity", "test_qwen3_tokenizer_text_generation_xla.jl"))
        include(chapter_test("episode03_model_family_and_large_weights", "chapter10_gpt2_hf_parity", "test_gpt2_hf_parity_xla.jl"))
        include(chapter_test("episode03_model_family_and_large_weights", "chapter11_qwen3_dense_family", "test_qwen3_dense_family_xla.jl"))
        include(chapter_test("episode04_efficient_inference_and_quantization", "chapter16_qwen3_xla_decode_quant", "test_qwen3_quantized_dequantization_xla.jl"))
        include(chapter_test("episode05_deployment_memory_and_sampling", "chapter20_qwen3_8b_xla_deployment", "test_qwen3_xla_deployment_xla.jl"))
        include(chapter_test("episode05_deployment_memory_and_sampling", "chapter23_qwen3_xla_device_sampling", "test_qwen3_device_sampling_xla.jl"))
        include(chapter_test("episode06_qwen3_moe_and_model_expansion", "chapter24_qwen3_moe_architecture", "qwen3_moe_device_sparse_dispatch_xla_test.jl"))
    end
end

if lowercase(get(ENV, "LIFEAI_TEST_CUDA", "false")) in ("1", "true", "yes")
    @testset "CUDA episode extensions" begin
        include(lifeai_test_path("test_flint_decode_kernels.jl"))
        flint_kv_decode_checks(CUDA.cu)
        include(lifeai_test_path("test_flint_kv_long.jl"))
        include(lifeai_test_path("test_flint_long_attention.jl"))
        include(lifeai_test_path("test_flint_single_attention.jl"))
        include(lifeai_test_path("test_flint_prefill_cuda.jl"))
        include(joinpath(LIFEAI_REPO_ROOT, "scripts", "verify_flint_cuda.jl"))
        @testset "Ripple native CUDA parity" begin
            ripple_numerical_checks(CUDA.cu)
            ripple_offload_checks(CUDA.cu)
            ripple_device_reader_checks(CUDA.cu)
            ripple_int4_gemv_checks(CUDA.cu)
        end
        include(joinpath(LIFEAI_REPO_ROOT, "scripts", "verify_qwen3_vl_parameter_binding_cuda.jl"))
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter146_qwen3_vl_workspace_ownership",
            "test_qwen3_vl_workspace_ownership_cuda.jl",
        ))
        include(chapter_test("episode06_qwen3_moe_and_model_expansion", "chapter24_qwen3_moe_architecture", "qwen3_moe_device_sparse_dispatch_cuda_test.jl"))
        include(chapter_test("episode06_qwen3_moe_and_model_expansion", "chapter28_qwen3_moe_scattered_cache", "qwen3_moe_scattered_cache_cuda_test.jl"))
        include(chapter_test("episode06_qwen3_moe_and_model_expansion", "chapter29_qwen3_moe_scattered_reuse", "qwen3_moe_scattered_reuse_cuda_test.jl"))
        include(chapter_test("episode06_qwen3_moe_and_model_expansion", "chapter30_qwen3_moe_async_miss_pipeline", "qwen3_moe_async_miss_pipeline_cuda_test.jl"))
        include(chapter_test("episode06_qwen3_moe_and_model_expansion", "chapter35_qwen3_moe_host_buffer_reuse", "qwen3_moe_host_buffer_reuse_cuda_test.jl"))
        include(chapter_test("episode06_qwen3_moe_and_model_expansion", "chapter41_qwen3_moe_grouped_scattered", "qwen3_moe_grouped_scattered_cuda_test.jl"))
    end
end

if lowercase(get(ENV, "LIFEAI_TEST_NATIVE_FP4", "false")) in ("1", "true", "yes")
    @testset "Native NVFP4 CUDA GEMM" begin
        include(joinpath(LIFEAI_REPO_ROOT, "scripts", "verify_flint_nvfp4_native.jl"))
        include(lifeai_test_path("test_nvfp4_decode_optimized.jl"))
        include(lifeai_test_path("test_nvfp4_multi_projection.jl"))
        include(lifeai_test_path("test_flint_decode_experts.jl"))
        include(lifeai_test_path("test_flint_decode_workspace.jl"))
        include(lifeai_test_path("test_flint_sm120.jl"))
        include(lifeai_test_path("test_flint_device_routing.jl"))
        include(lifeai_test_path("test_flint_decode_graph.jl"))
        include(lifeai_test_path("test_flint_prefill_experts.jl"))
        include(lifeai_test_path("test_nvfp4_host_portable.jl"))
        include(lifeai_test_path("test_nvfp4_compact.jl"))
        include(lifeai_test_path("test_nvfp4_streaming.jl"))
        include(lifeai_test_path("test_nvfp4_token_activation.jl"))
        include(lifeai_test_path("ripple", "test_ripple_nvfp4_native.jl"))
    end
end
