using Test, LifeAI
using BFloat16s: BFloat16
using Random: MersenneTwister

# Recount the unpadded prefix at each step without using the history buffer.
function _ch196_check(row; repetition_penalty=1f0, presence_penalty=0f0,
    frequency_penalty=0f0, repetition_window=nothing, penalize_prompt=true)
    history = penalize_prompt ? copy(row.prompt_ids) : Int[]
    for t in row.trace
        ids = repetition_window === nothing ? history : last(history, repetition_window)
        scores = copy(t.logits)
        if presence_penalty != 0 || frequency_penalty != 0
            @test t.presence_penalty === Float32(presence_penalty)
            @test t.frequency_penalty === Float32(frequency_penalty)
            @test t.penalized_count == length(unique(ids))
        else
            @test !hasproperty(t, :presence_penalty)
            @test !hasproperty(t, :frequency_penalty)
        end
        for id in unique(ids)
            x = scores[id]
            scaled = x < 0 ? x * repetition_penalty : x / repetition_penalty
            scores[id] = scaled - (presence_penalty + frequency_penalty * count(==(id), ids))
        end
        @test t.top_logit ≈ maximum(scores) atol=1e-6
        if hasproperty(t, :model_logprob)
            raw = exp.(Float64.(t.logits) .- maximum(t.logits))
            @test t.model_logprob ≈ log(raw[t.token_id] / sum(raw)) atol=1e-12
        end
        if row.strategy === :greedy
            @test t.token_id == argmax(scores)
        else
            ref = _ch160_choice(scores, t.sample_uniform; temperature=t.temperature,
                top_k=t.top_k, top_p=t.top_p)
            @test t.token_id == ref.token
            @test t.distribution.token_ids == ref.ids
            @test t.distribution.logits ≈ ref.logits atol=1e-6
            @test t.distribution.probabilities ≈ ref.probabilities atol=2e-6
        end
        push!(history, t.token_id)
    end
end

@testset "Chapter 196 — independent penalties and shared sampling scratch" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        requests = [merge(_ch159_text(length(ids)), (; input_ids=ids))
            for ids in ([2, 2], [3, 4, 3, 3], [1, 2, 1], [4, 4, 4, 2, 1])]
        draws = rand(MersenneTwister(196), 4, 4)
        shared = (; repetition_penalty=1.25f0, presence_penalty=0.125f0,
            frequency_penalty=-0.375f0, repetition_window=3)
        disabled = (; repetition_penalty=1, presence_penalty=0, frequency_penalty=0)
        answer = (; repetition_penalty=1, presence_penalty=0, frequency_penalty=0.5f0,
            penalize_prompt=false, repetition_window=2)
        overrides = [nothing, (; strategy=:greedy), (; disabled..., top_k=7, top_p=0.83f0),
            (; answer..., top_k=11, top_p=0.9f0)]
        opts = (; strategy=:sample, stop_token_ids=Int[], capture_logits=true, top_logprobs=2,
            capture_distribution=true, max_new_tokens=4)
        run(cache) = generate_hf_qwen3_vl_batch_tokens(p, requests; opts..., shared...,
            cache, sampling_by_request=overrides, sample_uniforms=draws, pad_token_id=32)
        batch = run(:static)
        rows = batch.results
        @test rows == run(:dynamic).results == run(batch.cache).results
        @test rows[2].strategy === :greedy
        @test first(rows[2].generated_ids) == 3
        _ch196_check(rows[1]; shared...)
        _ch196_check(rows[2]; shared...)
        _ch196_check(rows[3])
        _ch196_check(rows[4]; answer...)

        req = requests[1]
        single = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
            opts..., shared..., sample_uniforms=draws[:, 1])
        @test single.generated_ids == rows[1].generated_ids
        @test vec(single.prefill.logits) == first(single.trace).logits
        _ch196_check(single; shared...)

        # Alter one returned snapshot. No other step or column may change.
        prior = [rows[1].trace..., rows[3].trace..., rows[4].trace[1:end-1]...]
        saved = deepcopy(prior)
        t = last(rows[4].trace)
        fill!(t.logits, NaN)
        fill!(t.distribution.token_ids, 0)
        fill!(t.distribution.logits, NaN)
        fill!(t.distribution.probabilities, NaN)
        @test prior == saved
    end
end

@testset "Chapter 196 — multimodal overrides and preflight" begin
    f = _ch151_video_fixture()
    args = (f.tower, f.parameters, f.tokenizer)
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, video)]
    opts = (; processor_spec=f.processor, video_processor_spec=f.video_processor,
        cache=:static, max_new_tokens=3, stop_token_ids=Int[], capture_logits=true,
        presence_penalty=-0.25f0, frequency_penalty=-0.5f0)
    batch(; kw...) = generate_hf_qwen3_vl_batch(args..., chats; opts..., kw...)
    out = batch(; sampling_by_request=[nothing, (; frequency_penalty=0)])
    for (b, row) in enumerate(out.results)
        frequency_penalty = b == 1 ? -0.5f0 : 0f0
        single = generate_hf_qwen3_vl(args..., chats[b]; opts..., frequency_penalty)
        @test single.generated_ids == row.generated_ids
        _ch196_check(row; presence_penalty=-0.25f0, frequency_penalty)
        _ch196_check(single; presence_penalty=-0.25f0, frequency_penalty)
    end
    cache = out.cache
    before, calls = _ch159_snapshot(cache), f.tower.calls[]
    rng = MersenneTwister(196)
    for bad in ((; presence_penalty=true), (; presence_penalty=-2.01),
                (; frequency_penalty=NaN), (; frequency_penalty=2.01))
        @test_throws ArgumentError batch(; cache, rng, strategy=:sample, max_new_tokens=[3, 0],
            sampling_by_request=[nothing, bad])
        @test_throws ArgumentError generate_hf_qwen3_vl(args..., chats[1]; opts..., rng, bad...)
        @test isequal(_ch159_snapshot(cache), before)
    end
    @test f.tower.calls[] == calls
    @test rand(rng) == rand(MersenneTwister(196))
end
