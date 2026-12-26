using Test, LifeAI
using Random: MersenneTwister

# Independent filtering and inverse CDF reference, without production helpers.
function _ch160_choice(logits, u; temperature=0.7f0, top_k=7, top_p=0.83f0)
    scores = Float32.(vec(logits)) ./ Float32(temperature)
    ranked = sortperm(eachindex(scores); by=i -> (-scores[i], i))
    kept = ranked[1:min(top_k, length(ranked))]
    p = exp.(Float64.(scores[kept]) .- maximum(scores[kept]))
    p ./= sum(p)
    cutoff = something(findfirst(>=(Float64(Float32(top_p))), cumsum(p)), length(p))
    kept = sort(kept[1:cutoff])
    p = exp.(Float64.(scores[kept]) .- maximum(scores[kept]))
    p ./= sum(p)
    selected = something(findfirst(>(u), cumsum(p)), length(p))
    return (; token=kept[selected], ids=kept, probabilities=p, logits=scores[kept])
end

@testset "Chapter 160 batched replayable sampling" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        visual = _ch45_tiny_prefill_inputs()
        visual = merge(visual, (; vision_features=_ch158_convert(visual.vision_features, T)))
        layout = Qwen3VLRopeLayout(repeat(reshape(0:2, 1, 3, 1), 3, 1, 1),
            zeros(Int, 1, 1), falses(3, 1), trues(3, 1))
        requests = [visual, (; input_ids=[2, 3, 4], rope_layout=layout)]
        draws = [0.173 0.913; 0.637 0.291; 0.913 0.471]
        options = (; max_new_tokens=3, stop_token_ids=Int[], capture_logits=true,
            strategy=:sample, temperature=0.7f0, top_k=7, top_p=0.83f0,
            sample_uniforms=draws, capture_distribution=true)
        dynamic = generate_hf_qwen3_vl_batch_tokens(p, requests; options...)
        fresh = generate_hf_qwen3_vl_batch_tokens(p, requests; options...,
            cache=:static, static_capacity=12)
        cache = init_qwen3_vl_batch_static_kv_cache(p; capacity=12, batch_size=3)
        pointers = [(pointer(l.keys), pointer(l.values)) for l in cache.layers]
        for mode in (fresh.cache, cache, cache)
            out = generate_hf_qwen3_vl_batch_tokens(p, requests; options..., cache=mode)
            @test out.cache === mode
            for b in 1:2
                @test out.results[b].generated_ids == dynamic.results[b].generated_ids
                for (s, trace) in enumerate(out.results[b].trace)
                    oracle = _ch160_choice(trace.logits, draws[s, b])
                    @test trace.token_id == oracle.token
                    @test trace.sample_uniform === draws[s, b]
                    @test trace.distribution.token_ids == oracle.ids
                    @test trace.distribution.hf_token_ids == oracle.ids .- 1
                    @test trace.distribution.logits == oracle.logits
                    @test trace.distribution.probabilities ≈ oracle.probabilities rtol=2e-6 atol=2e-7
                    @test trace.sampled_probability ≈ oracle.probabilities[findfirst(==(oracle.token), oracle.ids)] rtol=2e-6
                    @test Float32.(trace.logits) ≈ Float32.(dynamic.results[b].trace[s].logits) atol=(T === Float32 ? 2f-6 : 0.002f0)
                end
                req = requests[b]
                single = generate_hf_qwen3_vl_tokens(p, req.input_ids, req.rope_layout;
                    options..., sample_uniforms=draws[:, b],
                    vision_features=get(req, :vision_features, nothing))
                @test out.results[b].generated_ids == single.generated_ids
            end
        end
        @test pointers == [(pointer(l.keys), pointer(l.values)) for l in cache.layers]
        # Explicit draws consume no random state.
        rng = MersenneTwister(160)
        untouched = copy(rng)
        generate_hf_qwen3_vl_batch_tokens(p, requests; options..., rng)
        @test rand(rng) == rand(untouched)
        a = generate_hf_qwen3_vl_batch_tokens(p, requests; options...,
            sample_uniforms=nothing, rng=MersenneTwister(160))
        b = generate_hf_qwen3_vl_batch_tokens(p, requests; options...,
            sample_uniforms=nothing, rng=MersenneTwister(160), cache=:static, static_capacity=12)
        @test [r.generated_ids for r in a.results] == [r.generated_ids for r in b.results]
        replay = [a.results[col].trace[row].sample_uniform for row in 1:3, col in 1:2]
        again = generate_hf_qwen3_vl_batch_tokens(p, requests; options..., sample_uniforms=replay)
        @test [r.generated_ids for r in a.results] == [r.generated_ids for r in again.results]
        greedy = generate_hf_qwen3_vl_batch_tokens(p, requests; max_new_tokens=3, stop_token_ids=Int[])
        k1 = generate_hf_qwen3_vl_batch_tokens(p, requests; options..., top_k=1)
        @test [r.generated_ids for r in k1.results] == [r.generated_ids for r in greedy.results]
        # Zero logits make the per-row EOS schedule deterministic.
        tied = merge(p, (; final_norm=zero.(p.final_norm)))
        eos_draws = [0.1 0.9; 0.9 0.9; 0.9 0.1]
        stopped = generate_hf_qwen3_vl_batch_tokens(tied, requests; options...,
            top_k=2, top_p=1.0f0, sample_uniforms=eos_draws, stop_token_ids=[1], cache)
        @test stopped.results[1].generated_ids == [1]
        @test stopped.results[2].generated_ids == [2, 2, 1]
        @test all(r -> r.stop_reason === :eos, stopped.results)
        @test count(stopped.cache_mask[:, 1]) == 8
        @test count(stopped.cache_mask[:, 2]) == 5
        # A local set replaces the shared IDs. Column one ignores token 1,
        # then both columns finish on their own first occurrence of token 2.
        local_stops = (; options..., top_k=2, top_p=1.0f0, sample_uniforms=eos_draws,
            stop_token_ids=1, stop_token_ids_by_request=Any[(2,), Set([1, 2])])
        for mode in (:dynamic, :static, cache)
            independent = generate_hf_qwen3_vl_batch_tokens(tied, requests;
                local_stops..., cache=mode)
            @test independent.results[1].generated_ids == [1, 2]
            @test independent.results[2].generated_ids == [2]
            @test all(r -> r.stop_reason === :eos, independent.results)
            @test vec(sum(independent.cache_mask; dims=1)) == [9, 3]
            @test size(independent.cache_mask) == (9, 2)
        end
        capped = generate_hf_qwen3_vl_batch_tokens(tied, requests; options...,
            top_k=2, top_p=1.0f0, stop_token_ids=[1],
            max_new_tokens=[1, 2], sample_uniforms=eos_draws[1:2, :], cache)
        @test capped.results[1].stop_reason === :eos # EOS on the budget boundary
        @test capped.results[2].stop_reason === :length
        @test capped.results[2].trace == stopped.results[2].trace[1:2]
        @test cache.position == 9
        @test vec(sum(capped.cache_mask; dims=1)) == [8, 4]
        # A seeded run must also preserve every other column's draws after EOS.
        seed_options = (; options..., sample_uniforms=nothing, top_k=2, top_p=1.0f0)
        seed = first(i for i in 1:100 if begin
            r = MersenneTwister(i)
            rand(r, Float32) < 0.5 && rand(r, Float32) > 0.5
        end)
        free = generate_hf_qwen3_vl_batch_tokens(tied, requests;
            seed_options..., rng=MersenneTwister(seed))
        early = generate_hf_qwen3_vl_batch_tokens(tied, requests;
            seed_options..., rng=MersenneTwister(seed), stop_token_ids=[1], cache)
        @test length(early.results[1].trace) == 1
        n = length(early.results[2].trace)
        @test n >= 2
        @test early.results[2].trace == free.results[2].trace[1:n]
        overridden = generate_hf_qwen3_vl_batch_tokens(tied, requests;
            seed_options..., rng=MersenneTwister(seed), stop_token_ids=[1, 2],
            stop_token_ids_by_request=[nothing, Int[]], cache)
        @test overridden.results[1].trace == free.results[1].trace[1:1]
        @test overridden.results[1].stop_reason === :eos
        @test overridden.results[2].trace == free.results[2].trace
        @test overridden.results[2].stop_reason === :length
        # Reaching a column's budget must preserve the other column's RNG
        # stream, even if the first column never enters the vision tower.
        bare = (; visual.input_ids, visual.rope_layout)
        for k in (0, 1)
            limited = generate_hf_qwen3_vl_batch_tokens(tied,
                [k == 0 ? bare : visual, requests[2]]; seed_options...,
                rng=MersenneTwister(seed), max_new_tokens=[k, 3], cache)
            @test limited.results[1].trace == free.results[1].trace[1:k]
            @test limited.results[2].trace == free.results[2].trace
            @test count(limited.cache_mask[:, 1]) == (k == 0 ? 0 : 8)
            @test count(limited.attention_mask[:, 1]) == 8
        end
        snapshot = deepcopy(cache)
        # Stop IDs are validated even for a disabled column. No RNG or cache
        # state can be consumed by a failed request.
        for invalid in (1, [[1]], [1, 2], reshape([[1], [2]], 2, 1),
                        Any[nothing, "2"], Any[nothing, [true]], Any[nothing, [1.5]],
                        [[1], [0]], [[1], [p.spec.vocab_size + 1]],
                        Any[(), [big(typemax(Int)) + 1]])
            reject_rng = MersenneTwister(seed)
            @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(p, requests;
                seed_options..., cache, max_new_tokens=[3, 0], rng=reject_rng,
                stop_token_ids_by_request=invalid)
            @test rand(reject_rng) == rand(MersenneTwister(seed))
            @test isequal(_ch159_snapshot(cache), _ch159_snapshot(snapshot))
        end
        for invalid in ((;strategy=:unknown), (;temperature=0), (;top_k=0), (;top_p=1.1),
            (;sample_uniforms=zeros(2, 2)), (;sample_uniforms=zeros(3, 1)),
            (;sample_uniforms=[0.1, 0.2, 0.3]), (;sample_uniforms=fill(NaN, 3, 2)),
            (;max_new_tokens=[3]), (;max_new_tokens=[3, -1]),
            (;max_new_tokens=Any[3, true]), (;max_new_tokens=Any[3, 1.5]),
            (;max_new_tokens=[3, big(typemax(Int)) + 1]), (;max_new_tokens=[1, 2]),
            (;sample_uniforms=fill(1.0, 3, 2)), (;sample_uniforms=fill(-0.1, 3, 2)))
            @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(p, requests;
                options..., cache, invalid...)
            @test all(isequal(cache.layers[i].keys, snapshot.layers[i].keys) &&
                isequal(cache.layers[i].values, snapshot.layers[i].values) for i in eachindex(cache.layers))
            @test cache.position == snapshot.position
            @test cache.active_batch_size == snapshot.active_batch_size
        end
        for budget in (0, [0, 0])
            no_output = generate_hf_qwen3_vl_batch_tokens(p, requests; options..., cache,
                max_new_tokens=budget, sample_uniforms=zeros(0, 2))
            @test all(r -> isempty(r.trace) && isempty(r.generated_ids), no_output.results)
            @test cache.position == cache.active_batch_size == 0
        end
    end
end

@testset "Chapter 160 raw multimodal batch sampling" begin
    f = _ch151_video_fixture()
    image = (type="image", image=f.first_image)
    video = (type="video", video=f.frames, fps=2.0)
    chats = [[(role="user", content=Any[media, (type="text", text="Describe.")])]
        for media in (image, video)]
    options = (;max_new_tokens=2, stop_token_ids=Int[], strategy=:sample,
        top_k=5, top_p=0.9f0, temperature=0.8f0, sample_uniforms=[0.13 0.83; 0.47 0.29],
        capture_logits=true, capture_distribution=true,
        processor_spec=f.processor, video_processor_spec=f.video_processor)
    args = (f.tower, f.parameters, f.tokenizer)
    dynamic = generate_hf_qwen3_vl_batch(args..., chats; options...)
    static = generate_hf_qwen3_vl_batch(args..., chats; options..., cache=:static,
        static_capacity=maximum(dynamic.prompt_lengths)+2)
    reused = generate_hf_qwen3_vl_batch(args..., chats; options..., cache=static.cache)
    @test reused.cache === static.cache
    # Make the tokenizer's EOS distinct from both checkpoint defaults. Equal
    # logits and midpoint draws select this same token for both chats.
    checkpoint = _ch147_rebuild(f.parameters.checkpoint; eos_token_id=0, bos_token_id=1)
    tied = merge(f.parameters, (; checkpoint, final_norm=zero.(f.parameters.final_norm)))
    eos = first(f.tokenizer.eos_ids)
    draw = (eos - 0.5) / tied.spec.vocab_size
    selected = generate_hf_qwen3_vl_batch(f.tower, tied, f.tokenizer, chats;
        options..., cache=static.cache, stop_token_ids=nothing,
        stop_token_ids_by_request=[nothing, Int[]], top_k=tied.spec.vocab_size,
        top_p=1f0, sample_uniforms=fill(draw, 2, 2))
    @test selected.results[1].generated_ids == [eos]
    @test selected.results[1].stop_reason === :eos
    @test selected.results[2].generated_ids == [eos, eos]
    @test selected.results[2].stop_reason === :length
    calls = f.tower.calls[]
    before = _ch159_snapshot(static.cache)
    for invalid in ((; sample_uniforms=fill(NaN, 2, 2)), (; top_p=0),
                    (; max_new_tokens=[2, 0], stop_token_ids_by_request=[[1], [0]]),
                    (; strategy=:greedy), (; max_new_tokens=4, sample_uniforms=zeros(4, 2)))
        @test_throws ArgumentError generate_hf_qwen3_vl_batch(args..., chats;
            options..., cache=static.cache, invalid...)
        @test _ch159_snapshot(static.cache) == before
        @test f.tower.calls[] == calls
    end
    for b in 1:2
        single = generate_hf_qwen3_vl(args..., chats[b]; options...,
            sample_uniforms=options.sample_uniforms[:, b])
        @test dynamic.results[b].generated_ids == static.results[b].generated_ids == reused.results[b].generated_ids == single.generated_ids
        @test dynamic.results[b].completion == single.completion
    end
end
