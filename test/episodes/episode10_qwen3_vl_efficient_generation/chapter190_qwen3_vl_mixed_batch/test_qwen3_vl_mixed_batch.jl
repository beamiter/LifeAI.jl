using Test, LifeAI
using Random: MersenneTwister
using BFloat16s: BFloat16

@testset "Chapter 190 — mixed greedy and sampled columns" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        visual = _ch45_tiny_prefill_inputs()
        visual = merge(visual, (; vision_features=_ch158_convert(visual.vision_features, T)))
        requests = [visual, _ch159_text(3), _ch159_text(5)]
        draws = [0.23 0.35 0.87; 0.49 0.63 0.19; 0.71 0.11 0.57]
        shared = (; strategy=:sample, temperature=0.7f0, top_k=7, top_p=0.83f0)
        custom = (; temperature=1.2, top_k=4)
        policies = [nothing, (; strategy=:greedy), custom]
        opts = (; shared..., max_new_tokens=[2, 3, 3], stop_token_ids=Int[],
            sampling_by_request=policies, capture_distribution=true, capture_logits=true)
        generate(; kw...) = generate_hf_qwen3_vl_batch_tokens(p, requests; opts..., kw...)
        rng = MersenneTwister(190)
        mixed = generate(; sample_uniforms=draws, rng)
        @test rand(rng) == rand(MersenneTwister(190))
        @test [r.strategy for r in mixed.results] == [:sample, :greedy, :sample]
        cache = init_qwen3_vl_batch_static_kv_cache(p; capacity=12, batch_size=4)
        for mode in (:static, cache, cache)
            replay = generate(; sample_uniforms=draws, cache=mode)
            _ch159_compare(mixed, replay)
            @test replay.results == mixed.results
        end

        # Compare with single requests and a separate filtering / CDF oracle.
        for (b, req) in enumerate(requests)
            row = mixed.results[b]
            sampling = b == 2 ? (;) : (; shared..., (b == 3 ? custom : (;))...,
                sample_uniforms=draws[:, b])
            single = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
                vision_features=get(req, :vision_features, nothing), sampling...,
                stop_token_ids=Int[], max_new_tokens=opts.max_new_tokens[b])
            @test row.generated_ids == single.generated_ids
            for t in row.trace
                if b == 2
                    @test !hasproperty(t, :sample_uniform)
                    @test t.token_id == argmax(t.logits)
                else
                    k, temp = b == 1 ? (7, 0.7f0) : (4, 1.2f0)
                    @test (t.top_k, t.temperature, t.top_p) == (k, temp, 0.83f0)
                    @test t.sample_uniform === draws[t.step, b]
                    ref = _ch160_choice(t.logits, draws[t.step, b]; temperature=temp, top_k=k)
                    @test t.token_id == ref.token
                    @test t.distribution.token_ids == ref.ids
                end
            end
        end

        # Greedy, disabled and stopped neighbors retain their RNG slots.
        baseline = generate(; sampling_by_request=[nothing, nothing, custom],
            rng=MersenneTwister(190))
        events = Tuple{Int,Int}[]
        function stream(b, token)
            push!(events, (b, token))
            return b == 2 ? :stop : nothing
        end
        stopped = generate(; cache, on_token=stream, rng=MersenneTwister(190),
            max_new_tokens=[0, 3, 3])
        @test stopped.results[3].trace == baseline.results[3].trace
        @test [r.stop_reason for r in stopped.results] == [:length, :callback, :length]
        @test vec(sum(stopped.cache_mask; dims=1)) == [0, 3, 7]
        @test first.(events) == [2, 3, 3, 3]
        @test last.(events) == vcat(stopped.results[2].generated_ids, stopped.results[3].generated_ids)
        @test cache.position == 10
    end
end

@testset "Chapter 190 — streaming, replay and callback errors" begin
    p = _ch45_tiny_text_parameters()
    requests = [_ch159_text(2), _ch159_text(4)]
    draws = [0.04 0.57; 0.61 0.23; 0.88 0.11]
    policies = Any[nothing, (; strategy=:sample, top_k=3)]
    opts = (; max_new_tokens=3, stop_token_ids=Int[], capture_logits=true,
        sampling_by_request=policies, sample_uniforms=draws)
    baseline = generate_hf_qwen3_vl_batch_tokens(p, requests; opts..., cache=:static)
    cache = baseline.cache
    @test baseline.results[2].trace[1].temperature === 1.0f0
    @test baseline.results[2].trace[1].top_p === 1.0f0
    eos = first(baseline.results[1].generated_ids)
    # A callback must not be able to change a later column's validated inputs.
    function mutate_source(b, id)
        b == 1 || return nothing
        policies[2] = (; strategy=:greedy)
        fill!(draws, NaN)
        requests[2].rope_layout.rope_deltas[1] = typemax(Int)
        return :stop
    end
    out = generate_hf_qwen3_vl_batch_tokens(p, requests; opts..., cache,
        stop_token_ids_by_request=[[eos], nothing], on_token=mutate_source)
    @test out.results[1].generated_ids == [eos]
    @test out.results[1].stop_reason === :eos
    @test out.results[2] == baseline.results[2]
    @test all(isnan, draws)
    requests[2].rope_layout.rope_deltas[1] = 0
    @test_throws ErrorException generate_hf_qwen3_vl_batch_tokens(p, requests;
        cache, max_new_tokens=3, on_token=(b, id) -> b == 2 && error("cancel batch"))
    @test cache.position == cache.active_batch_size == 0
    rng = MersenneTwister(190)
    again = generate_hf_qwen3_vl_batch_tokens(p, requests; cache, max_new_tokens=3,
        sampling_by_request=policies, rng)
    @test again.results[1].generated_ids == baseline.results[1].generated_ids
    @test rand(rng) == rand(MersenneTwister(190))

    req = first(requests)
    tokens(; kw...) = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
        max_new_tokens=3, stop_token_ids=Int[], kw...)
    single = tokens(; cache=:static)
    for mode in (:dynamic, single.cache)
        seen = Int[]
        stop(id) = length(push!(seen, id)) == 2 ? :stop : nothing
        prefix = tokens(; cache=mode, on_token=stop)
        @test prefix.stop_reason === :callback
        @test prefix.generated_ids == seen == single.generated_ids[1:2]
        @test prefix.trace == single.trace[1:2]
        @test length(prefix.cache) == length(req.input_ids) + 1
        @test tokens(; cache=mode, on_token=id -> :stop, stop_token_ids=[eos]).stop_reason === :eos
        @test_throws ErrorException tokens(; cache=mode, on_token=id -> error("cancel"))
    end
    @test isempty(single.cache)
    @test tokens(; cache=single.cache).trace == single.trace
    @test isempty(tokens(; max_new_tokens=0, on_token=id -> error("unexpected token")).trace)
end

@testset "Chapter 190 — chat callbacks and preflight" begin
    f = _ch151_video_fixture()
    args = (f.tower, f.parameters, f.tokenizer)
    specs = (; processor_spec=f.processor, video_processor_spec=f.video_processor)
    image = (type="image", image=f.first_image)
    saved = Qwen3VLPreparedMedia(f.tower, (type="video", video=f.frames, fps=2.0); specs...)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
             for media in (image, (type="video", video=saved))]
    draws = [0.28 0.64; 0.45 0.37]
    opts = (; specs..., max_new_tokens=2, stop_token_ids=Int[], cache=:static)
    policy = (; strategy=:sample, temperature=0.9, top_k=5)
    seen = [Int[], Int[]]
    function receive(b, id)
        push!(seen[b], id)
        return b == 1 ? :stop : nothing
    end
    batch = generate_hf_qwen3_vl_batch(args..., chats; opts..., on_token=receive,
        sampling_by_request=[nothing, policy], sample_uniforms=draws)
    @test [r.generated_ids for r in batch.results] == seen
    @test [r.stop_reason for r in batch.results] == [:callback, :length]
    @test f.tower.calls[] == 2
    ids = Int[]
    single = generate_hf_qwen3_vl(args..., chats[2]; opts..., policy...,
        sample_uniforms=draws[:, 2], on_token=id -> push!(ids, id))
    @test single.generated_ids == ids == seen[2]
    @test single.completion == batch.results[2].completion
    @test f.tower.calls[] == 2

    # Even a disabled row must be validated before processing the raw image.
    cache = batch.cache
    before = _ch159_snapshot(cache)
    rng = MersenneTwister(190)
    for invalid in ((; on_token=id -> nothing), (; on_token=7),
        (; sampling_by_request=policy), (; sampling_by_request=[nothing]),
        (; sampling_by_request=fill(policy, 2, 1)),
        (; sampling_by_request=[policy, :greedy]),
        (; sampling_by_request=[policy, (; typo=1)]),
        (; sampling_by_request=[policy, (; strategy="greedy")]),
        (; sampling_by_request=[policy, (; strategy=:unknown)]),
        (; sampling_by_request=[policy, (; strategy=:greedy, top_k=1)]),
        (; sampling_by_request=[policy, (; strategy=:sample, top_k=true)]),
        (; sampling_by_request=[policy, (; strategy=:sample, top_p=NaN)]),
        (; sampling_by_request=[policy, (; strategy=:sample, temperature=1e-100)]),
        (; sampling_by_request=[policy, nothing], sample_uniforms=fill(NaN, 2, 2)),
        (; capture_distribution=true), (; sample_uniforms=draws))
        @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., chats;
            opts..., cache, rng, max_new_tokens=[2, 0], invalid...)
        @test isequal(_ch159_snapshot(cache), before)
    end
    previous = _ch147_snapshot(single.cache)
    @test_throws ArgumentError generate_hf_qwen3_vl(args..., chats[1];
        opts..., policy..., cache=single.cache, rng, on_token=(b, id) -> nothing)
    _ch147_unchanged(single.cache, previous)
    @test rand(rng) == rand(MersenneTwister(190))
    @test f.tower.calls[] == 2
end
