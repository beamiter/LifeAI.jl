using Test, LifeAI
using BFloat16s: BFloat16

@testset "Chapter 199 — Qwen3-VL shared prefixes and full-vocabulary scores" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        req = _ch45_tiny_prefill_inputs()
        vision_features = _ch158_convert(req.vision_features, T)
        args = (p, req.input_ids, req.rope_layout)
        paths = [[3], [3, 5], [3, 5, 7], [3, 5, 9], [3, 6, 1], [6, 2], [3, 5, 7]]
        scored = score_hf_qwen3_vl_tokens(args..., paths; vision_features)
        rows = scored.results
        @test scored.prompt_ids == req.input_ids
        @test scored.ranking === :sum
        @test scored.best_index == argmax([row.logprob for row in rows])
        @test scored.decode_steps == 4  # [3], [3,5], [3,6], [6]
        @test [row.token_ids for row in rows] == paths
        @test rows[3] == rows[7]

        # Force each path separately and normalize the original full logits.
        # This catches cache contamination across siblings and local masking.
        for (path, row) in zip(paths, rows)
            forced = generate_hf_qwen3_vl_tokens(args...; vision_features,
                max_new_tokens=length(path), allowed_token_sequences=[path],
                capture_logits=true, stop_token_ids=Int[])
            expected = Float64[]
            for step in forced.trace
                raw = Float64.(step.logits)
                centered = raw .- maximum(raw)
                push!(expected, centered[step.token_id] - log(sum(exp, centered)))
            end
            @test row.token_logprobs ≈ expected atol=1e-12
            @test row.logprob ≈ sum(expected) atol=1e-12
            @test row.mean_logprob ≈ sum(expected) / length(path) atol=1e-12
        end
        empty!(paths[3])
        empty!(req.input_ids)
        @test rows[3].token_ids == [3, 5, 7]
        @test scored.prompt_ids == collect(1:8)
    end

    p = _ch45_tiny_text_parameters()
    tied = merge(p, (; final_norm=zero.(p.final_norm)))
    text = _ch159_text(3)
    args = (tied, text.input_ids, text.rope_layout, [[8, 7], [8], [7]])
    @test score_hf_qwen3_vl_tokens(args...).best_index == 2
    mean = score_hf_qwen3_vl_tokens(args...; ranking=:mean)
    @test mean.best_index == 1
    @test mean.ranking === :mean
    @test all(row -> row.mean_logprob ≈ -log(p.spec.vocab_size), mean.results)

    # Summing 30 copies of -log(32) and dividing can spuriously beat a
    # one-token reply. Both candidates have identical per-token likelihoods.
    uniform = score_hf_qwen3_vl_tokens(tied, text.input_ids, text.rope_layout,
        [[8], fill(8, 30)]; ranking=:mean)
    @test uniform.results[1].mean_logprob == uniform.results[2].mean_logprob
    @test uniform.best_index == 1

    # The final prompt position can predict one token without decoding it.
    shift = p.spec.max_position_embeddings - length(text.input_ids)
    text.rope_layout.position_ids .+= shift
    text.rope_layout.rope_deltas .+= shift
    edge = (p, text.input_ids, text.rope_layout)
    @test score_hf_qwen3_vl_tokens(edge..., [[1], [2]]).decode_steps == 0
    @test_throws ArgumentError score_hf_qwen3_vl_tokens(edge..., [[1], [1, 2]])
    @test_throws ArgumentError score_hf_qwen3_vl_tokens(edge..., ["A"])
    visual = _ch45_tiny_prefill_inputs()
    @test_throws ArgumentError score_hf_qwen3_vl_tokens(
        p, visual.input_ids, visual.rope_layout, [[1]])
end

@testset "Chapter 199 — score image and video replies after one vision pass" begin
    f = _ch151_video_fixture()
    messages = [(role="user", content=Any[
        (type="image", image=f.first_image),
        (type="video", video=f.frames, fps=2.0),
        (type="text", text="What changes?")])]
    args = (f.tower, f.parameters, f.tokenizer, messages)
    options = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        add_vision_id=true)
    score(candidates; kw...) = score_hf_qwen3_vl(args..., candidates; options..., kw...)
    for bad in ([], [Int[]], [""], [[0]], [[f.parameters.spec.vocab_size + 1]],
                [fill(1, f.parameters.spec.max_position_embeddings)])
        @test_throws ArgumentError score(bad)
    end
    @test_throws ArgumentError score(["A"]; ranking=:invalid)
    @test f.tower.calls[] == 0

    replies = ["A", "AB", "A你", "AB"]
    paths = [encode(f.tokenizer, text; add_special_tokens=false) for text in replies]
    scored = score(replies; ranking=:mean)
    @test f.tower.calls[] == 1
    @test [row.token_ids for row in scored.results] == paths
    @test scored.best_index == argmax([row.mean_logprob for row in scored.results])
    @test score(paths; ranking=:mean) == scored
    @test f.tower.calls[] == 2
    generated = generate_hf_qwen3_vl(args...; options..., max_new_tokens=length(paths[3]),
        allowed_token_sequences=[paths[3]], stop_token_ids=Int[], top_logprobs=1)
    @test generated.prompt_ids == scored.prompt_ids
    @test [s.model_logprob for s in generated.trace] ≈ scored.results[3].token_logprobs
    low = (f.parameters, generated.prompt_ids, generated.rope_layout, paths)
    vision_features = f.tower.features[]
    @test_throws ArgumentError score_hf_qwen3_vl_tokens(low...; vision_features)
    @test score_hf_qwen3_vl_tokens(low...; vision_features, allow_video=true,
        ranking=:mean) == scored
end
