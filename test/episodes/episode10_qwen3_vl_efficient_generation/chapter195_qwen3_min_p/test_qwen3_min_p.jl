using Test, LifeAI
using BFloat16s: BFloat16
using Random: MersenneTwister

@testset "Chapter 195 — min-p after top-k and top-p per column" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        requests = [_ch159_text(n) for n in (2, 4, 3, 5)]
        draws = rand(MersenneTwister(195), 3, 4)
        settings = (; strategy=:sample, temperature=0.7f0, top_k=7, top_p=0.83f0,
            max_new_tokens=3, stop_token_ids=Int[], capture_logits=true, capture_distribution=true)
        policies = [nothing, (; min_p=nothing), (; min_p=1), (; strategy=:greedy)]
        run(cache) = generate_hf_qwen3_vl_batch_tokens(p, requests; settings...,
            cache, min_p=0.9, sampling_by_request=policies, sample_uniforms=draws)
        batch = run(:static)
        @test batch.results == run(:dynamic).results == run(batch.cache).results
        @test batch.results[4].strategy === :greedy
        @test all(t -> !hasproperty(t, :min_p), batch.results[4].trace)
        for (b, ratio) in enumerate((0.9f0, nothing, 1f0))
            req = requests[b]
            single = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
                settings..., min_p=ratio, sample_uniforms=draws[:, b])
            row = batch.results[b]
            @test single.generated_ids == row.generated_ids
            for t in (row.trace..., single.trace...)
                @test hasproperty(t, :min_p) == (ratio !== nothing)
                @test get(t, :min_p, nothing) === ratio
                u = draws[t.step, b]
                ref = _ch160_choice(t.logits, u)
                cutoff = something(ratio, 0f0) * maximum(ref.probabilities)
                keep = ref.probabilities .>= cutoff
                ids, probs = ref.ids[keep], ref.probabilities[keep]
                probs ./= sum(probs)
                @test t.candidate_count == length(ids)
                @test t.distribution.token_ids == ids
                @test t.distribution.probabilities ≈ probs atol=2e-6
                @test t.token_id == ids[findfirst(>(u), cumsum(probs))]
            end
        end
    end
end

@testset "Chapter 195 — tied maxima and chat validation before vision work" begin
    f = _ch151_video_fixture()
    tied = merge(f.parameters, (; final_norm=zero.(f.parameters.final_norm)))
    args = (f.tower, tied, f.tokenizer)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, video)]
    options = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        strategy=:sample, top_k=4, min_p=1, cache=:static, max_new_tokens=2, stop_token_ids=Int[])
    batch(; kw...) = generate_hf_qwen3_vl_batch(args..., chats; options..., kw...)
    draws = [0.05 0.69; 0.35 0.99]
    out = batch(; sample_uniforms=draws)
    for (b, row) in enumerate(out.results)
        single = generate_hf_qwen3_vl(args..., chats[b]; options..., sample_uniforms=draws[:, b])
        @test single.trace == row.trace
        @test row.generated_ids == [2b - 1, 2b]
        @test all(t -> t.min_p === 1f0 && t.candidate_count == 4, row.trace)
    end

    cache = out.cache
    before, calls = _ch159_snapshot(cache), f.tower.calls[]
    rng = MersenneTwister(195)
    for bad in ((; min_p=true), (; min_p=-0.1), (; min_p=1.1), (; min_p=NaN),
                (; min_p=1e-100), (; strategy=:greedy, min_p=0))
        @test_throws ArgumentError batch(; cache, rng, max_new_tokens=[2, 0],
            sampling_by_request=[nothing, bad])
        @test_throws ArgumentError generate_hf_qwen3_vl(args..., chats[1]; options..., rng, bad...)
        @test isequal(_ch159_snapshot(cache), before)
    end
    @test f.tower.calls[] == calls
    @test rand(rng) == rand(MersenneTwister(195))
end
