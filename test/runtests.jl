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
end

@testset "Episode 09 — Qwen3-VL multimodal perception" begin
    @testset "Chapter 43 — Vision architecture parity" begin
        episode = "episode09_qwen3_vl_multimodal_perception"
        chapter = "chapter43_qwen3_vl_vision_architecture"
        include(chapter_test(episode, chapter, "test_qwen3_vl_contract.jl"))
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_processor_and_input.jl",
        ))
        include(chapter_test(episode, chapter, "test_qwen3_vl_tiny_forward.jl"))
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_real_checkpoint.jl",
        ))
    end

    @testset "Chapter 44 — Raw processor and multimodal decoder prefill" begin
        episode = "episode09_qwen3_vl_multimodal_perception"
        chapter = "chapter44_qwen3_vl_multimodal_prefill"
        include(chapter_test(episode, chapter, "test_qwen3_vl_tokenizer.jl"))
        include(chapter_test(episode, chapter, "test_qwen3_vl_raw_processor.jl"))
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_placeholders_and_mrope.jl",
        ))
        include(chapter_test(episode, chapter, "test_qwen3_vl_tiny_decoder.jl"))
    end

    @testset "Chapter 45 — Dynamic multimodal cache and greedy decode" begin
        episode = "episode09_qwen3_vl_multimodal_perception"
        chapter = "chapter45_qwen3_vl_dynamic_decode"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_dynamic_decode.jl",
        ))
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_attention_width.jl",
        ))
    end
end

@testset "Episode 10 — Qwen3-VL efficient generation" begin
    @testset "Chapter 46 — Static multimodal cache" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter46_qwen3_vl_static_cache"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_static_cache.jl",
        ))
    end
    @testset "Chapter 47 — Long-generation allocation profile" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter47_qwen3_vl_long_generation_profile"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_long_generation_profile.jl",
        ))
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_attention_scratch.jl",
        ))
    end
    @testset "Chapter 48 — MLP activation scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter48_qwen3_vl_mlp_activation"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_mlp_activation.jl",
        ))
    end
    @testset "Chapter 49 — QK RoPE scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter49_qwen3_vl_qk_rope"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_qk_rope.jl",
        ))
    end
    @testset "Chapter 50 — QK norm scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter50_qwen3_vl_qk_norm"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_qk_norm.jl",
        ))
    end
    @testset "Chapter 51 — hidden RMSNorm scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter51_qwen3_vl_hidden_norm"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_hidden_norm.jl",
        ))
    end
    @testset "Chapter 52 — gate/up scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter52_qwen3_vl_gate_up"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_gate_up.jl",
        ))
    end
    @testset "Chapter 53 — hidden residual scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter53_qwen3_vl_hidden_residual"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_hidden_residual.jl",
        ))
    end
    @testset "Chapter 54 — tied logits scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter54_qwen3_vl_tied_logits"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_tied_logits.jl",
        ))
    end
    @testset "Chapter 55 — QKV projection scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter55_qwen3_vl_qkv"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_qkv.jl",
        ))
    end
    @testset "Chapter 57 — token embedding scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter57_qwen3_vl_token_embedding"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_token_embedding.jl",
        ))
    end
    @testset "Chapter 61 — mRoPE scratch" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter61_qwen3_vl_mrope"
        include(chapter_test(
            episode,
            chapter,
            "test_qwen3_vl_mrope.jl",
        ))
    end
    @testset "Chapter 145 — decode parameter binding" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter145_qwen3_vl_parameter_binding",
            "test_qwen3_vl_parameter_binding.jl",
        ))
    end
    @testset "Chapter 147 — explicit generation cache reuse" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter147_qwen3_vl_generation_reuse",
            "test_qwen3_vl_generation_reuse.jl",
        ))
    end
    @testset "Chapter 148 — reproducible sampled generation" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter148_qwen3_vl_sampling",
            "test_qwen3_vl_sampling.jl",
        ))
    end
    @testset "Chapter 149 — multi-image generation" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter149_qwen3_vl_multi_image",
            "test_qwen3_vl_multi_image.jl",
        ))
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter149_qwen3_vl_multi_image",
            "test_qwen3_vl_attention_context_stride.jl",
        ))
    end
    @testset "Chapter 151 — video multi-frame generation" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter151_qwen3_vl_video",
            "test_qwen3_vl_video.jl",
        ))
    end
    @testset "Chapter 152 — video container demuxing and sampling" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter152_qwen3_vl_video_container",
            "test_qwen3_vl_video_container.jl",
        ))
    end
    @testset "Chapter 157 — long video frame attention" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter157_qwen3_vl_long_video",
            "test_qwen3_vl_frame_attention.jl",
        ))
    end
    @testset "Chapter 158 — left-padded batched generation" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter158_qwen3_vl_batch"
        include(chapter_test(episode, chapter, "test_qwen3_vl_batch.jl"))
        include(chapter_test(episode, chapter, "test_qwen3_vl_batch_chat.jl"))
    end
    @testset "Chapter 159 — bounded batch KV storage" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter159_qwen3_vl_batch_static",
            "test_qwen3_vl_batch_static.jl",
        ))
    end
    @testset "Chapter 160 — batch sampling and replay" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter160_qwen3_vl_batch_sampling",
            "test_qwen3_vl_batch_sampling.jl",
        ))
    end
    @testset "Chapter 162 — adjacent video frame pairs" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter162_qwen3_vl_frame_pairs",
            "test_qwen3_vl_frame_pairs.jl",
        ))
    end
    @testset "Chapter 163 — motion from localized frames" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter163_qwen3_vl_motion",
            "test_qwen3_vl_motion.jl",
        ))
    end
    @testset "Chapter 164 — visual precision" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter164_qwen3_vl_precision",
            "test_qwen3_vl_precision.jl",
        ))
    end
    @testset "Chapter 165 — multiple boxes and identity association" begin
        episode = "episode10_qwen3_vl_efficient_generation"
        chapter = "chapter165_qwen3_vl_multi_motion"
        include(chapter_test(episode, chapter, "test_qwen3_vl_grounding_boxes.jl"))
        include(chapter_test(episode, chapter, "test_qwen3_vl_pair_tracking.jl"))
    end
    @testset "Chapter 166 — occlusion and identity recovery" begin
        include(chapter_test(
            "episode10_qwen3_vl_efficient_generation",
            "chapter166_qwen3_vl_occlusion",
            "test_qwen3_vl_occlusion.jl",
        ))
    end
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter168_qwen3_vl_video_preprocessing",
        "test_qwen3_vl_video_preprocessing.jl",
    ))
end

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
