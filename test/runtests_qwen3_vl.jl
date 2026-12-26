# Run the same Qwen3-VL tests, in fixture dependency order, from either
# Pkg.test() or julia --project=. test/runtests_qwen3_vl.jl.
using Test, Random
import LifeAI

if !isdefined(@__MODULE__, :chapter_test)
    include(joinpath(@__DIR__, "support", "repository_test_assets.jl"))
    chapter_test(episode, chapter, filename) =
        joinpath(LIFEAI_TEST_ROOT, "episodes", episode, chapter, filename)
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
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter169_qwen3_vl_prepared_media",
        "test_qwen3_vl_prepared_media.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter170_qwen3_vl_real_tracking",
        "test_qwen3_vl_real_tracking.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter190_qwen3_vl_mixed_batch",
        "test_qwen3_vl_mixed_batch.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter191_qwen3_text_stream",
        "test_qwen3_text_stream.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter192_qwen3_stop_strings",
        "test_qwen3_stop_strings.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter193_qwen3_repetition",
        "test_qwen3_repetition.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter194_qwen3_logprobs",
        "test_qwen3_logprobs.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter195_qwen3_min_p",
        "test_qwen3_min_p.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter196_qwen3_penalties",
        "test_qwen3_penalties.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter197_qwen3_token_controls",
        "test_qwen3_token_controls.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter198_qwen3_token_sequences",
        "test_qwen3_token_sequences.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter199_qwen3_continuation_scoring",
        "test_qwen3_continuation_scoring.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter200_qwen3_scoring_efficiency",
        "test_qwen3_vl_static_scoring.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter201_qwen3_reusable_scoring",
        "test_qwen3_vl_reusable_scoring.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter202_qwen3_top_continuations",
        "test_qwen3_vl_top_continuations.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter203_qwen3_continuation_decisions",
        "test_qwen3_vl_continuation_decisions.jl",
    ))
    include(chapter_test(
        "episode10_qwen3_vl_efficient_generation",
        "chapter204_qwen3_candidate_reuse",
        "test_qwen3_vl_candidate_reuse.jl",
    ))
end
