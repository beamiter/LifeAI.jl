using Test, LifeAI
using BFloat16s: BFloat16
using Random: MersenneTwister

# Rebuild a fresh distinct-ID set from the entire prefix, independently of
# the production ring buffer, then apply Chapter 160's sampling reference.
function _ch193_check_scores(row, penalty, window, include_prompt)
    prefix = include_prompt ? copy(row.prompt_ids) : Int[]
    for t in row.trace
        prior = unique(window === nothing ? prefix : last(prefix, window))
        expected = copy(t.logits)
        if penalty != 1
            @test t.repetition_penalty === penalty
            @test t.repetition_window === window
            @test t.penalize_prompt === include_prompt
            @test t.penalized_count == length(prior)
            for id in prior
                x = expected[id]
                expected[id] = x < 0 ? x * penalty : x / penalty
            end
        else
            @test !hasproperty(t, :penalized_count)
        end
        ranked = sortperm(expected; rev=true)
        @test t.top_logit == expected[ranked[1]]
        @test t.second_token_id == ranked[2]
        @test t.margin == expected[ranked[1]] - expected[ranked[2]]
        if row.strategy === :greedy
            @test t.token_id == first(ranked)
        else
            reference = _ch160_choice(expected, t.sample_uniform;
                temperature=t.temperature, top_k=t.top_k, top_p=t.top_p)
            @test t.distribution.token_ids == reference.ids
            @test t.distribution.logits == reference.logits
            @test t.distribution.probabilities ≈ reference.probabilities atol=2e-6
            @test t.token_id == reference.token
        end
        push!(prefix, t.token_id)
    end
end

@testset "Chapter 193 — repetition history per column and per request" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        short = merge(_ch159_text(2), (; input_ids=[2, 2]))
        requests = [short, _ch159_text(5), _ch159_text(3), _ch159_text(4)]
        draws = rand(MersenneTwister(193), 5, 4)
        overrides = Any[(; strategy=:greedy), (; repetition_window=nothing),
            (; repetition_penalty=1.5, penalize_prompt=false, repetition_window=2),
            (; repetition_penalty=1)]
        sampling = (; strategy=:sample, top_k=7, top_p=0.83f0, temperature=0.7f0)
        opts = (; sampling..., stop_token_ids=Int[], max_new_tokens=5, sample_uniforms=draws,
            pad_token_id=32, capture_logits=true, capture_distribution=true)
        batch(; kw...) = generate_hf_qwen3_vl_batch_tokens(p, requests; opts...,
            repetition_penalty=1.25, repetition_window=3, sampling_by_request=overrides, kw...)
        mixed = batch()
        control = generate_hf_qwen3_vl_batch_tokens(p, requests; opts...)
        @test mixed.results[1].trace[1].penalized_count == 1 # Neither duplicates nor left padding
        @test mixed.results[4] == control.results[4]
        for b in 1:4
            @test mixed.results[b].trace[1].logits == control.results[b].trace[1].logits
        end
        _ch193_check_scores(mixed.results[1], 1.25f0, 3, true)
        _ch193_check_scores(mixed.results[2], 1.25f0, nothing, true)
        _ch193_check_scores(mixed.results[3], 1.5f0, 2, false)
        _ch193_check_scores(mixed.results[4], 1f0, 3, true)
        static = batch(; cache=:static)
        @test static.results == mixed.results
        # Mutating the source policies during decode must not change later
        # columns. A completed column also keeps its place in the draw matrix.
        function stop_first(b, id)
            b == 1 || return nothing
            overrides[2] = (; repetition_penalty=0.5)
            return :stop
        end
        early = batch(; cache=static.cache, on_token=stop_first)
        @test early.results[1].stop_reason === :callback
        @test early.results[2:4] == mixed.results[2:4]
        overrides[2] = (; repetition_window=nothing)
        @test batch(; cache=static.cache).results == mixed.results

        req = requests[3]
        single = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
            sampling..., max_new_tokens=5, stop_token_ids=Int[], capture_logits=true,
            capture_distribution=true, sample_uniforms=draws[:, 3], repetition_penalty=1.5,
            penalize_prompt=false, repetition_window=2)
        @test single.generated_ids == mixed.results[3].generated_ids
        @test vec(single.prefill.logits) == single.trace[1].logits
        _ch193_check_scores(single, 1.5f0, 2, false)
    end
end

@testset "Chapter 193 — multimodal prompt scope and preflight" begin
    f = _ch151_video_fixture()
    args = (f.tower, f.parameters, f.tokenizer)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, video)]
    opts = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        max_new_tokens=3, stop_token_ids=Int[], cache=:static, capture_logits=true,
        repetition_penalty=1.2f0)
    batch(; kw...) = generate_hf_qwen3_vl_batch(args..., chats; opts..., kw...)
    out = batch(; sampling_by_request=[nothing, (; penalize_prompt=false)])
    for (b, row) in enumerate(out.results)
        _ch193_check_scores(row, 1.2f0, nothing, b == 1)
        single = generate_hf_qwen3_vl(args..., chats[b]; opts..., penalize_prompt=b == 1)
        @test row.generated_ids == single.generated_ids
        @test row.completion == single.completion
        _ch193_check_scores(single, 1.2f0, nothing, b == 1)
    end
    cache = out.cache
    before = _ch159_snapshot(cache)
    calls = f.tower.calls[]
    rng = MersenneTwister(193)
    for bad in ((; repetition_penalty=-1), (; repetition_penalty=NaN),
                (; repetition_window=0), (; repetition_window=true), (; penalize_prompt=0))
        @test_throws ArgumentError batch(; cache, rng, strategy=:sample, max_new_tokens=[3, 0],
            sampling_by_request=[nothing, bad])
        @test_throws ArgumentError generate_hf_qwen3_vl(args..., chats[1]; opts..., rng, bad...)
        @test isequal(_ch159_snapshot(cache), before)
    end
    @test f.tower.calls[] == calls
    @test rand(rng) == rand(MersenneTwister(193))
end
