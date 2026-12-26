using Test, LifeAI
using BFloat16s: BFloat16
using Random: MersenneTwister

# Rebuild the full adjusted vocabulary before selecting allowed IDs. The
# reference sampler returns offsets, which must be mapped back into that vocabulary.
function _ch197_check(row, ids, bias)
    history = copy(row.prompt_ids)
    for t in row.trace
        scores = copy(t.logits)
        for id in unique(history)
            x = scores[id]
            scores[id] = (x < 0 ? x * 1.25f0 : x / 1.25f0) - 0.25f0
        end
        for (id, delta) in bias
            scores[id] += Float32(delta)
        end
        ranked = ids[sortperm(scores[ids]; rev=true)]
        second = ranked[min(2, length(ranked))]
        @test t.top_logit == scores[first(ranked)]
        @test t.second_token_id == second
        @test t.second_hf_token_id == second - 1
        @test t.second_logit == scores[second]
        @test t.hf_token_id == t.token_id - 1
        if row.strategy === :sample
            ref = _ch160_choice(scores[ids], t.sample_uniform;
                temperature=t.temperature, top_k=t.top_k, top_p=t.top_p)
            @test t.token_id == ids[ref.token]
            @test t.distribution.token_ids == ids[ref.ids]
            @test t.distribution.hf_token_ids == ids[ref.ids] .- 1
            @test t.distribution.logits == ref.logits
            @test t.distribution.probabilities ≈ ref.probabilities atol=2e-6
        else
            @test t.token_id == first(ranked)
        end
        raw = exp.(Float64.(t.logits) .- maximum(t.logits))
        @test t.model_logprob ≈ log(raw[t.token_id] / sum(raw)) atol=1e-12
        @test [x.token_id for x in t.top_logprobs] == sortperm(t.logits; rev=true)[1:4]
        push!(history, t.token_id)
    end
end

@testset "Chapter 197 — vocabulary IDs across mixed policies and cache reuse" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        requests = [_ch159_text(n) for n in (5, 3, 4, 2, 1, 6)]
        draws = rand(MersenneTwister(197), 3, length(requests))
        allowed = [22, 5, 2, 5, 19]
        bias = Dict(32 => 80.0, 5 => 1.75, 19 => -2.0)
        custom = Dict(17 => 2.0)
        policies = [nothing, (; strategy=:greedy), (; strategy=:greedy, logit_bias=nothing),
            (; allowed_token_ids=nothing), (; allowed_token_ids=(17, 17), logit_bias=custom),
            (; allowed_token_ids=nothing, logit_bias=nothing)]
        opts = (; strategy=:sample, top_k=3, top_p=0.9f0, temperature=0.75f0,
            repetition_penalty=1.25f0, presence_penalty=0.25f0,
            allowed_token_ids=allowed, logit_bias=bias, capture_logits=true,
            capture_distribution=true, top_logprobs=4, max_new_tokens=3, stop_token_ids=Int[])
        batch(; kw...) = generate_hf_qwen3_vl_batch_tokens(p, requests; opts...,
            sampling_by_request=policies, sample_uniforms=draws, kw...)
        out = batch(; cache=:static)
        rows = out.results
        @test rows == batch().results
        @test rows[2].generated_ids == fill(5, 3)
        @test rows[4].generated_ids == fill(32, 3)
        @test rows[5].generated_ids == fill(17, 3)
        ids = [2, 5, 19, 22]
        _ch197_check(rows[1], ids, bias)
        _ch197_check(rows[2], ids, bias)
        _ch197_check(rows[3], ids, ())
        _ch197_check(rows[4], 1:32, bias)
        _ch197_check(rows[5], [17], custom)
        _ch197_check(rows[6], 1:32, ())
        req = requests[1]
        single = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
            opts..., sample_uniforms=draws[:, 1])
        @test single.generated_ids == rows[1].generated_ids
        @test vec(single.prefill.logits) == first(single.trace).logits
        _ch197_check(single, ids, bias)

        # Neither later columns nor subsequent steps can see caller mutations.
        function mutate(column, token)
            column == 1 || return
            fill!(allowed, 1)
            empty!(bias)
            custom[17] = -100
            policies[2] = nothing
        end
        @test batch(; cache=out.cache, on_token=mutate).results == rows
    end
end

@testset "Chapter 197 — chat controls and preflight" begin
    f = _ch151_video_fixture()
    args = (f.tower, f.parameters, f.tokenizer)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, video)]
    a, b = encode(f.tokenizer, "A!"; add_special_tokens=false)
    opts = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        allowed_token_ids=(a, b), logit_bias=Dict(a => 10), stop_token_ids=Int[],
        cache=:static, max_new_tokens=2)
    batch(; kw...) = generate_hf_qwen3_vl_batch(args..., chats; opts..., kw...)
    sample = (; strategy=:sample, top_k=1, logit_bias=Dict(b => 10))
    draws = fill(0.25, 2, 2)
    out = batch(; sampling_by_request=[nothing, sample], sample_uniforms=draws)
    @test [r.completion for r in out.results] == ["AA", "!!"]
    for i in 1:2
        overrides = i == 1 ? (;) : (; sample..., sample_uniforms=draws[:, i])
        single = generate_hf_qwen3_vl(args..., chats[i]; opts..., overrides...)
        @test single.generated_ids == out.results[i].generated_ids
    end
    cache = out.cache
    before, calls = _ch159_snapshot(cache), f.tower.calls[]
    rng = MersenneTwister(197)
    for bad in ((; allowed_token_ids=Int[]), (; allowed_token_ids=(0,)),
                (; allowed_token_ids=[true]), (; logit_bias=Dict(a => NaN)),
                (; logit_bias=Dict(a => 101)), (; logit_bias=Dict(f.parameters.spec.vocab_size + 1 => 1)))
        @test_throws ArgumentError batch(; cache, rng, strategy=:sample, max_new_tokens=[2, 0],
            sampling_by_request=[nothing, bad])
        @test_throws ArgumentError generate_hf_qwen3_vl(args..., chats[1]; opts..., rng, bad...)
        @test isequal(_ch159_snapshot(cache), before)
    end
    @test f.tower.calls[] == calls
    @test rand(rng) == rand(MersenneTwister(197))
end
