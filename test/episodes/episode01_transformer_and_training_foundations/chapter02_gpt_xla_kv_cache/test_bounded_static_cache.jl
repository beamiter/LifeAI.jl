using Test
using Random: Xoshiro
using Lux
import LifeAI

function _ch203_static_model(; learned=false, max_seq_len=12)
    options = learned ?
        (; use_rope=false, position_embedding_type=:learned_absolute, use_bias=true,
            lm_head_bias=false, mlp_type=:gelu_new) :
        (; num_kv_heads=2, use_qk_norm=true, norm_type=:rmsnorm,
            rope_style=:rotate_half, mlp_type=:swiglu)
    return LifeAI.GPTModel(19, 16, 4, 1; max_seq_len, tie_embeddings=true, options...)
end

_ch203_kv_bytes(cache) = sum(sizeof(c.keys) + sizeof(c.values) for c in cache.layers)

@testset "Bounded static KV allocates only the requested physical window" begin
    init = LifeAI.init_static_kv_cache
    model = _ch203_static_model()
    for bad in (true, false, 0, -1, 13, 1.0, nothing, big(typemax(Int)) + 1)
        @test_throws ArgumentError init(model; capacity=bad,
            device=x -> error("capacity must be checked before transfer"))
    end
    one = init(model; capacity=UInt8(1), dtype=Float16)
    @test one.max_seq_len === 1
    @test _ch203_kv_bytes(one) == 2 * model.num_layers * model.head_dim *
        model.num_kv_heads * sizeof(Float16)

    tokens = [1 2; 3 4; 5 6; 7 8]
    for learned in (false, true)
        m = _ch203_static_model(; learned)
        ps, st = Lux.setup(Xoshiro(203), m)
        expected, _ = m(tokens, ps, st)
        full = init(m; batch_size=2)
        cache = init(m; batch_size=2, capacity=Int128(4))
        @test full.max_seq_len == full.model_max_seq_len == m.max_seq_len
        @test cache.max_seq_len === 4
        @test cache.model_max_seq_len == m.max_seq_len
        @test 3 * _ch203_kv_bytes(cache) == _ch203_kv_bytes(full)
        @test all(size(c.keys) == (m.head_dim, m.num_kv_heads, 4, 2) for c in cache.layers)

        # Matching physical dimensions do not bind another model's window.
        other = _ch203_static_model(; learned, max_seq_len=4)
        raw = LifeAI.StaticGPTKVCache(cache.layers, 0, 2, 4)
        @test_throws DimensionMismatch LifeAI.prefill(m, ps, st, tokens, raw)
        @test_throws DimensionMismatch LifeAI.prefill(other, ps, st, tokens, cache)
        @test_throws ArgumentError LifeAI.prefill(m, ps, st, vcat(tokens, [9 10]), cache)
        @test all(all(iszero, c.keys) && all(iszero, c.values) for c in cache.layers)

        buffers = cache.layers
        logits, cache, state = LifeAI.prefill(m, ps, st, tokens[1:2, :], cache;
            logits_to_keep=1)
        @test logits ≈ expected[:, 2:2, :] atol=1f-5 rtol=1f-4
        for i in 3:4
            logits, cache, state = LifeAI.decode_step(m, ps, state, tokens[i, :], cache)
            @test logits ≈ expected[:, i:i, :] atol=1f-5 rtol=1f-4
            @test cache.layers === buffers
            @test length(cache) == i
            @test cache.max_seq_len == 4 && cache.model_max_seq_len == 12
        end
        snapshot = deepcopy(cache.layers)
        @test_throws ArgumentError LifeAI.decode_step(m, ps, state, [9, 10], cache)
        @test all(a.keys == b.keys && a.values == b.values for (a, b) in zip(snapshot, buffers))
        # With the default window the same next token is still valid.
        _, full, state = LifeAI.prefill(m, ps, st, tokens, full)
        _, full, _ = LifeAI.decode_step(m, ps, state, [9, 10], full)
        @test length(full) == 5
    end
end

if lowercase(get(ENV, "LIFEAI_TEST_XLA", "false")) in ("1", "true", "yes")
    @testset "XLA reuses bounded KV executables after reset" begin
        model = _ch203_static_model()
        ps, st = Lux.setup(Xoshiro(203), model)
        @test_throws ArgumentError LifeAI.XLAKVDecoder(model, ps, st;
            capacity=true, xla_backend="cpu")
        decoder = LifeAI.XLAKVDecoder(model, ps, st; capacity=Int32(4), xla_backend="cpu")
        @test decoder.capacity == decoder.cache.max_seq_len == 4
        @test size(first(decoder.cache.layers).keys, 3) == 4
        decode = nothing
        prefill = nothing
        for ids in ([1, 2, 3, 4], [7, 6, 5, 4])
            expected, _ = model(reshape(ids, :, 1), ps, st)
            logits, cache, _ = LifeAI.xla_prefill!(decoder, ids[1:2])
            @test Array(logits) ≈ expected[:, 1:2, :] atol=1f-5 rtol=1f-4
            thunk = only(values(decoder.prefill_thunks))
            prefill === nothing && (prefill = thunk)
            @test thunk === prefill
            for i in 3:4
                logits, cache, _ = LifeAI.xla_decode_step!(decoder, ids[i])
                @test Array(logits) ≈ expected[:, i:i, :] atol=1f-5 rtol=1f-4
                @test Int(cache.position) == decoder.host_position == i
                @test cache.max_seq_len == 4 && cache.model_max_seq_len == 12
                decode === nothing && (decode = decoder.decode_thunk)
                @test decoder.decode_thunk === decode
            end
            @test_throws ArgumentError LifeAI.xla_decode_step!(decoder, 5)
            @test_throws ArgumentError LifeAI.xla_prefill!(decoder, [ids; 5])
            @test_throws ArgumentError LifeAI.generate_xla_cached!(decoder, ids;
                max_new_tokens=typemax(Int))
            @test Int(decoder.cache.position) == decoder.host_position == 4
            LifeAI._reset_xla_cache!(decoder)
            @test Int(decoder.cache.position) == decoder.host_position == 0
            @test decoder.cache.max_seq_len == 4 && decoder.cache.model_max_seq_len == 12
        end
        options = (; temperature=0.8, top_k=7, top_p=0.9, min_p=0.2, max_new_tokens=3)
        expected, _ = LifeAI.generate_cached(model, ps, st, [1, 2]; options..., rng=Xoshiro(717))
        @test_throws ArgumentError LifeAI.generate_xla_cached!(decoder, [1, 2]; options..., min_p=-1)
        @test decoder.host_position == 0
        actual, _ = LifeAI.generate_xla_cached!(decoder, [1, 2]; options..., rng=Xoshiro(717))
        @test actual == expected
        LifeAI._reset_xla_cache!(decoder)
        # A full-window cache fits the same model but not these compiled shapes.
        decoder.cache = LifeAI._xla_static_cache(model, 1, Float32, decoder.device)
        @test_throws DimensionMismatch LifeAI.xla_prefill!(decoder, [1, 2])
    end
end
