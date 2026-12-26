using Test, LifeAI
using BFloat16s: BFloat16
using Random: MersenneTwister

function _ch194_compare(row, ref, n)
    @test row.generated_ids == ref.generated_ids
    @test row.stop_reason == ref.stop_reason
    @test length(row.trace) == length(ref.trace) == length(row.generated_ids)
    for (step, raw) in zip(row.trace, ref.trace)
        @test !hasproperty(raw, :model_logprob)
        @test !hasproperty(raw, :top_logprobs)
        @test step.logits === nothing
        @test step.token_id == raw.token_id
        if row.strategy === :sample
            @test step.sample_uniform == raw.sample_uniform
            @test step.sampled_probability == raw.sampled_probability
            @test step.distribution == raw.distribution
        end
        if n === nothing
            @test step == merge(raw, (; logits=nothing))
            continue
        end
        weights = exp.(Float64.(raw.logits) .- maximum(raw.logits))
        logprobs = log.(weights ./ sum(weights))
        ids = sortperm(raw.logits; rev=true)[1:n]
        @test step.model_logprob ≈ logprobs[step.token_id] atol=1e-12
        @test [x.token_id for x in step.top_logprobs] == ids
        @test [x.hf_token_id for x in step.top_logprobs] == ids .- 1
        @test [x.logprob for x in step.top_logprobs] ≈ logprobs[ids] atol=1e-12
    end
end

@testset "Chapter 194 — per-request model log probabilities" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        requests = [_ch159_text(n) for n in (2, 5, 3, 4, 1)]
        settings = (; strategy=:sample, temperature=0.75f0, top_k=6, top_p=0.85f0,
            repetition_penalty=1.25f0, stop_token_ids=Int[], capture_distribution=true)
        run(; kw...) = generate_hf_qwen3_vl_batch_tokens(p, requests; settings...,
            max_new_tokens=[2, 4, 3, 1, 0], kw...)
        rng, control_rng = MersenneTwister(194), MersenneTwister(194)
        greedy = (; strategy=:greedy)
        baseline = run(; rng=control_rng, capture_logits=true, cache=:static,
            sampling_by_request=[greedy, nothing, nothing, nothing, nothing])
        overrides = [greedy, (; top_logprobs=0), (; top_logprobs=nothing),
            (; top_logprobs=p.spec.vocab_size), nothing]
        scored = run(; rng, cache=baseline.cache, top_logprobs=UInt8(3),
            sampling_by_request=overrides)
        @test rand(rng) == rand(control_rng)
        @test scored.cache === baseline.cache
        @test isempty(scored.results[5].trace)
        for (b, n) in enumerate((3, 0, nothing, p.spec.vocab_size, 3))
            _ch194_compare(scored.results[b], baseline.results[b], n)
        end
        dynamic = run(; rng=MersenneTwister(194), top_logprobs=3, sampling_by_request=overrides)
        @test dynamic.results == scored.results

        req = requests[2]
        single(; kw...) = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
            settings..., max_new_tokens=3, sample_uniforms=[0.25, 0.5, 0.75], kw...)
        raw = single(; capture_logits=true)
        _ch194_compare(single(; cache=:static, top_logprobs=4), raw, 4)
    end
end

@testset "Chapter 194 — multimodal stops and preflight" begin
    f = _ch151_video_fixture()
    # A uniform model allows the selected ID to land outside the raw top N.
    tied = merge(f.parameters, (; final_norm=zero.(f.parameters.final_norm)))
    args = (f.tower, tied, f.tokenizer)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, video)]
    vocab = tied.spec.vocab_size
    ids = encode(f.tokenizer, "A!"; add_special_tokens=false)
    draws = (ids .- 0.5) ./ vocab
    options = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        strategy=:sample, top_k=vocab, top_p=1f0, cache=:static, max_new_tokens=2)
    batch(; kw...) = generate_hf_qwen3_vl_batch(args..., chats; options..., kw...)
    result = batch(; top_logprobs=3, sampling_by_request=[nothing, (; top_logprobs=0)],
        sample_uniforms=hcat(draws, draws), stop_strings_by_request=["A", "!"])
    @test [r.completion for r in result.results] == ["", "A"]
    for (b, row) in enumerate(result.results)
        @test row.stop_reason === :stop_string
        @test row.generated_ids == ids[1:b]
        @test [s.token_id for s in row.trace] == row.generated_ids
        @test all(s -> s.model_logprob ≈ -log(vocab), row.trace)
        n = b == 1 ? 3 : 0
        @test [x.token_id for x in last(row.trace).top_logprobs] == collect(1:n)
        single = generate_hf_qwen3_vl(args..., chats[b]; options..., sample_uniforms=draws,
            stop_strings=b == 1 ? "A" : "!", top_logprobs=n)
        @test single.trace == row.trace
    end

    cache = result.cache
    before, calls = _ch159_snapshot(cache), f.tower.calls[]
    rng = MersenneTwister(194)
    for bad in (true, 1.0, -1, vocab + 1, big(typemax(Int)) + 1)
        @test_throws ArgumentError batch(; cache, rng, max_new_tokens=[2, 0],
            sampling_by_request=[nothing, (; top_logprobs=bad)])
        @test_throws ArgumentError generate_hf_qwen3_vl(args..., chats[1]; options..., rng,
            top_logprobs=bad)
        @test isequal(_ch159_snapshot(cache), before)
    end
    @test f.tower.calls[] == calls
    @test rand(rng) == rand(MersenneTwister(194))
end
