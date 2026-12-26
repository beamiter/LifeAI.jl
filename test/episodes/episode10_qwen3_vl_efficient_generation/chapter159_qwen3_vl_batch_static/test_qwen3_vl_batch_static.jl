using Test, LifeAI
using BFloat16s: BFloat16
if !isdefined(@__MODULE__, :_ch158_convert)
    include(joinpath(@__DIR__, "..", "chapter158_qwen3_vl_batch", "test_qwen3_vl_batch.jl"))
end

function _ch159_text(n)
    layout = Qwen3VLRopeLayout(repeat(reshape(0:(n - 1), 1, n, 1), 3, 1, 1),
        zeros(Int, 1, 1), falses(n, 1), trues(n, 1))
    return (; input_ids=collect(1:n), rope_layout=layout)
end

function _ch159_snapshot(cache)
    (; position=cache.position, active_batch_size=cache.active_batch_size,
        keys=map(l -> copy(l.keys), cache.layers), values=map(l -> copy(l.values), cache.layers))
end

function _ch159_compare(dynamic, static)
    @test dynamic.cache_mask == static.cache_mask
    @test dynamic.attention_mask == static.attention_mask
    @test length(dynamic.results) == length(static.results)
    for (d, s) in zip(dynamic.results, static.results)
        @test d.prompt_ids == s.prompt_ids
        @test d.generated_ids == s.generated_ids
        @test d.stop_reason == s.stop_reason
        @test length(d.trace) == length(s.trace)
        for (dt, st) in zip(d.trace, s.trace)
            @test dt.logits == st.logits
        end
    end
    for (d, s) in zip(dynamic.cache_layers, static.cache_layers)
        @test size(d.keys) == size(s.keys)
        # Padding rows have no semantic K/V contract.
        for b in axes(dynamic.cache_mask, 2), k in axes(dynamic.cache_mask, 1)
            dynamic.cache_mask[k, b] || continue
            @test d.keys[:, :, k, b] == s.keys[:, :, k, b]
            @test d.values[:, :, k, b] == s.values[:, :, k, b]
        end
    end
end

@testset "Chapter 159 reusable batched static KV" begin
    for T in (Float32, BFloat16)
        p = _ch158_convert(_ch45_tiny_text_parameters(), T)
        visual = _ch45_tiny_prefill_inputs()
        visual = merge(visual, (; vision_features=_ch158_convert(visual.vision_features, T)))
        requests = [visual, _ch159_text(3)]
        cache = init_qwen3_vl_batch_static_kv_cache(p; capacity=16, batch_size=3)
        storage = map(l -> (l.keys, l.values), cache.layers)
        kwargs = (; max_new_tokens=4, stop_token_ids=Int[], capture_logits=true)
        dynamic = generate_hf_qwen3_vl_batch_tokens(p, requests; kwargs...)
        created = generate_hf_qwen3_vl_batch_tokens(p, requests; kwargs..., cache=:static, static_capacity=16)
        reused = generate_hf_qwen3_vl_batch_tokens(p, requests; kwargs..., cache)
        _ch159_compare(dynamic, created)
        _ch159_compare(dynamic, reused)
        @test reused.cache === cache
        @test cache.position == 11
        @test cache.active_batch_size == 2
        @test all(size(l.keys) == (p.spec.head_dim, p.spec.num_key_value_heads, 16, 3) for l in cache.layers)
        @test all(size(l.keys, 3) == cache.position && size(l.keys, 4) == 2 for l in reused.cache_layers)
        eos = dynamic.results[1].generated_ids[1]
        for batch_requests in ([visual], [_ch159_text(2), visual, _ch159_text(5)], [_ch159_text(4), _ch159_text(1)])
            opts = (; max_new_tokens=4, stop_token_ids=[eos], capture_logits=true)
            d = generate_hf_qwen3_vl_batch_tokens(p, batch_requests; opts...)
            s = generate_hf_qwen3_vl_batch_tokens(p, batch_requests; opts..., cache)
            _ch159_compare(d, s)
            @test cache.active_batch_size == length(batch_requests)
            @test cache.position == size(s.cache_mask, 1)
            @test all(l.keys === saved[1] && l.values === saved[2] for (l, saved) in zip(cache.layers, storage))
        end
        # The first column is at its final mRoPE coordinate. It may predict
        # once while the second column continues to append decode positions.
        edge = _ch159_text(3)
        shift = p.spec.max_position_embeddings - length(edge.input_ids)
        edge.rope_layout.position_ids .+= shift
        edge.rope_layout.rope_deltas .+= shift
        mixed = [edge, visual]
        opts = (; kwargs..., max_new_tokens=[1, 4])
        d = generate_hf_qwen3_vl_batch_tokens(p, mixed; opts...)
        s = generate_hf_qwen3_vl_batch_tokens(p, mixed; opts..., cache)
        _ch159_compare(d, s)
        @test vec(sum(s.cache_mask; dims=1)) == [3, 11]
        @test length.(getproperty.(s.results, :generated_ids)) == [1, 4]

        # Greedy token 1 appears in all active columns. Without a checkpoint
        # there are no implicit stop IDs, and explicit IDs are one-based.
        tied = merge(p, (; final_norm=zero.(p.final_norm)))
        columns = [_ch159_text(n) for n in (3, 4, 2)]
        limits = (; max_new_tokens=[3, 1, 0],
            stop_token_ids_by_request=[nothing, [1, 1], [1]])
        free = generate_hf_qwen3_vl_batch_tokens(tied, columns; limits..., cache)
        @test [r.generated_ids for r in free.results] == [[1, 1, 1], [1], Int[]]
        @test [r.stop_reason for r in free.results] == [:length, :eos, :length]
        @test vec(sum(free.cache_mask; dims=1)) == [5, 4, 0]
        # A checkpoint uses zero-based role IDs, converted before inheritance.
        checkpoint = (; text=p.spec, eos_token_id=0, bos_token_id=1,
            image_token_id=30, video_token_id=31)
        inherited = generate_hf_qwen3_vl_batch_tokens(merge(tied, (; checkpoint)),
            columns; limits..., cache)
        @test inherited.results[1].generated_ids == [1]
        @test inherited.results[1].stop_reason === :eos
        @test cache.position == 4
        before = _ch159_snapshot(cache)
        invalid = deepcopy(_ch159_text(3))
        invalid.input_ids[1] = 0
        badshape = merge(p, (; embedding=p.embedding[1:end-1, :]))
        otherdtype = _ch158_convert(p, T === Float32 ? BFloat16 : Float32)
        for operation in (
            () -> generate_hf_qwen3_vl_batch_tokens(p, mixed; cache, max_new_tokens=[2, 4]),
            () -> generate_hf_qwen3_vl_batch_tokens(p, [visual, invalid]; cache, max_new_tokens=2),
            () -> generate_hf_qwen3_vl_batch_tokens(p, requests; cache, max_new_tokens=10),
            () -> generate_hf_qwen3_vl_batch_tokens(p, fill(_ch159_text(2), 4); cache, max_new_tokens=2),
            () -> generate_hf_qwen3_vl_batch_tokens(otherdtype, requests; cache, max_new_tokens=2),
        )
            @test_throws ArgumentError operation()
            @test isequal(_ch159_snapshot(cache), before)
        end
        @test_throws DimensionMismatch generate_hf_qwen3_vl_batch_tokens(
            badshape, requests; cache, max_new_tokens=2)
        @test isequal(_ch159_snapshot(cache), before)
        reset_qwen3_vl_static_kv_cache!(cache)
        @test cache.position == cache.active_batch_size == 0
        @test isequal(map(l -> l.keys, cache.layers), before.keys)
        no_output = generate_hf_qwen3_vl_batch_tokens(p, requests; cache, max_new_tokens=0)
        @test no_output.cache === cache
        @test cache.position == cache.active_batch_size == 0
        @test size(no_output.cache_mask) == (0, 2)
        @test all(isempty(r.generated_ids) for r in no_output.results)
        reset_qwen3_vl_static_kv_cache!(cache; clear=true)
        @test all(all(iszero, l.keys) && all(iszero, l.values) for l in cache.layers)
        @test cache.position == cache.active_batch_size == 0
        @test all(l.keys === saved[1] && l.values === saved[2] for (l, saved) in zip(cache.layers, storage))
        @test_throws ArgumentError init_qwen3_vl_batch_static_kv_cache(p; capacity=0, batch_size=2)
        @test_throws ArgumentError init_qwen3_vl_batch_static_kv_cache(p; capacity=16, batch_size=0)
    end
end

if lowercase(get(ENV, "LIFEAI_TEST_CUDA", "false")) in ("1", "true", "yes")
    using CUDA
    @testset "Chapter 159 cache device mismatch" begin
        p = _ch45_tiny_text_parameters()
        move(x) = x isa NamedTuple ? NamedTuple{keys(x)}(map(move, values(x))) :
            x isa Tuple ? map(move, x) : x isa AbstractArray ? CUDA.cu(x) : x
        device_parameters = move(p)
        host_cache = init_qwen3_vl_batch_static_kv_cache(p; capacity=16, batch_size=2)
        device_cache = init_qwen3_vl_batch_static_kv_cache(device_parameters; capacity=16, batch_size=2)
        for (parameters, cache) in ((p, device_cache), (device_parameters, host_cache))
            @test_throws ArgumentError generate_hf_qwen3_vl_batch_tokens(parameters,
                [_ch159_text(3)]; cache, max_new_tokens=2)
            @test cache.position == cache.active_batch_size == 0
        end
    end
end
