using Test, LifeAI
using BFloat16s: BFloat16

@testset "Chapter 201 — reusable visual token prompts" begin
    paths = [[2, 3, 4, 5, 6], [2, 3], [2, 9, 1], [8, 7, 6, 1], [8], [2, 3]]
    short = [[8], [2], [1]]
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        req = _ch45_tiny_prefill_inputs()
        args = (p, req.input_ids, req.rope_layout)
        vision_features = _ch158_convert(req.vision_features, T)
        expected = score_hf_qwen3_vl_tokens(args..., paths; vision_features)
        single = score_hf_qwen3_vl_tokens(args..., short; vision_features)
        reordered = score_hf_qwen3_vl_tokens(args..., reverse(paths);
            vision_features, ranking=:mean)
        prompts = [prepare_hf_qwen3_vl_token_scoring(args...;
            vision_features, max_candidate_tokens=5, cache) for cache in (:dynamic, :static)]

        # After prefill all evidence comes from the retained prompt. No later
        # call can reread the prompt buffer, rotary coordinates or vision data.
        empty!(req.input_ids)
        fill!(req.rope_layout.position_ids, -1)
        fill!(req.rope_layout.rope_deltas, 1000)
        fill!(req.rope_layout.visual_mask, false)
        for values in (vision_features.visual_embeddings, vision_features.deepstack...)
            fill!(values, T(NaN))
        end
        for prompt in prompts
            @test prompt isa HFScoringPrompt
            out = score_hf_continuations(prompt, paths)
            @test out == expected
            empty!(out.prompt_ids)
            empty!(out.results[1].token_ids)
            fill!(out.results[1].token_logprobs, NaN)
            @test score_hf_continuations(prompt, short) == single
            @test score_hf_continuations(prompt, reverse(paths); ranking=:mean) == reordered
            @test_throws ArgumentError score_hf_continuations(prompt, [[1], fill(2, 6)])
            @test_throws ArgumentError score_hf_continuations(prompt, ["A"])
            @test_throws ArgumentError score_hf_continuations(prompt, [[0]])
            @test score_hf_continuations(prompt, paths) == expected
        end
    end
end

@testset "Chapter 201 — prepared VL capacity and rotary boundaries" begin
    p = _ch45_tiny_text_parameters()
    edge = _ch159_text(p.spec.max_position_embeddings - 1)
    fill!(edge.input_ids, 1)
    args = (p, edge.input_ids, edge.rope_layout)
    @test_throws UndefKeywordError prepare_hf_qwen3_vl_token_scoring(args...)
    for cache in (:dynamic, :static)
        prepare(n) = prepare_hf_qwen3_vl_token_scoring(args...; max_candidate_tokens=n, cache)
        @test_throws ArgumentError prepare(3)
        prompt = prepare(2)
        paths = [[1, 2], [1], [2, 4]]
        @test score_hf_continuations(prompt, paths) ==
            score_hf_qwen3_vl_tokens(args..., paths)
        @test_throws ArgumentError score_hf_continuations(prompt, [[2, 4, 6]])
        @test score_hf_continuations(prompt, [[3]]).decode_steps == 0
    end
    edge.rope_layout.position_ids .+= 1
    edge.rope_layout.rope_deltas .+= 1
    @test_throws ArgumentError prepare_hf_qwen3_vl_token_scoring(args...;
        max_candidate_tokens=2)
    root = prepare_hf_qwen3_vl_token_scoring(args...; max_candidate_tokens=1, cache=:static)
    @test score_hf_continuations(root, [[1], [2]]).decode_steps == 0
end

@testset "Chapter 201 — one vision pass for repeated image and video scoring" begin
    for mode in (:dynamic, :static)
        f = _ch151_video_fixture()
        messages = [(role="user", content=Any[
            (type="image", image=f.second_image),
            (type="video", video=f.frames, fps=2.0),
            (type="text", text="What changed?")])]
        args = (f.tower, f.parameters, f.tokenizer, messages)
        options = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
            add_vision_id=true)
        prepare(limit; cache=mode) = prepare_hf_qwen3_vl_scoring(args...;
            options..., max_candidate_tokens=limit, cache)
        for bad in (false, 0, -1, 1.0, typemax(Int), f.parameters.spec.max_position_embeddings)
            @test_throws ArgumentError prepare(bad)
        end
        @test_throws ArgumentError prepare(4; cache=:full)
        @test f.tower.calls[] == 0

        replies = ["A", "A你", "A12", "XY", "XY"]
        paths = [encode(f.tokenizer, text; add_special_tokens=false) for text in replies]
        limit = maximum(length, paths)
        expected = score_hf_qwen3_vl(args..., replies; options..., ranking=:mean)
        before = f.tower.calls[]
        prompt = prepare(limit)
        @test f.tower.calls[] == before + 1
        empty!(messages)
        fill!(f.second_image, 0)
        empty!(f.frames)
        fill!(f.tower.features[].visual_embeddings, NaN32)
        @test score_hf_continuations(prompt, replies; ranking=:mean) == expected
        @test score_hf_continuations(prompt, reverse(paths)).results == reverse(expected.results)
        @test_throws ArgumentError score_hf_continuations(prompt, [repeat("A", limit + 1)])
        @test_throws ArgumentError score_hf_continuations(prompt, replies; ranking=:invalid)
        @test score_hf_continuations(prompt, paths; ranking=:mean) == expected
        @test f.tower.calls[] == before + 1
    end
end
