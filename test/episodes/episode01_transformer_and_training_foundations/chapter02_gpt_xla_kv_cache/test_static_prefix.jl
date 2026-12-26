using Test
using Random: Xoshiro
using Lux
import LifeAI

@testset "Static attention ignores every slot beyond the logical prefix" begin
    rng = Xoshiro(201)
    attend = LifeAI._scaled_dot_product_attention_valid_prefix
    for kv_heads in (4, 2, 1), batch in (1, 2), n in (1, 3, 7)
        q = randn(rng, Float32, 8, 4, 1, batch)
        k = randn(rng, Float32, 8, kv_heads, 7, batch)
        v = randn(rng, Float32, size(k))
        k[:, :, (n + 1):end, :] .= NaN32
        v[:, :, (n + 1):end, :] .= Inf32
        v[1, :, (n + 1):end, :] .= -Inf32
        v[2, :, (n + 1):end, :] .= NaN32
        expected, _ = LifeAI.manual_scaled_dot_product_attention(
            q, k[:, :, 1:n, :], v[:, :, 1:n, :]; is_causal=false)
        actual = attend(q, k, v, Int32(n))
        @test all(isfinite, actual)
        @test actual ≈ expected atol=2f-6
        q16, k16, v16 = Float16.(q), Float16.(k), Float16.(v)
        expected16, _ = LifeAI.manual_scaled_dot_product_attention(
            q16, k16[:, :, 1:n, :], v16[:, :, 1:n, :]; is_causal=false)
        actual16 = attend(q16, k16, v16, n)
        @test eltype(actual16) === Float16
        @test actual16 ≈ expected16 rtol=1f-3
    end
    q = ones(Float32, 2, 1, 1, 1)
    for bad in (0, -1, 2, true)
        @test_throws ArgumentError attend(q, q, q, bad)
    end
end

# Seed the entire cache with invalid values. Prefill and decode must overwrite
# each position before using it, without depending on the unwritten suffix.
function _ch201_poisoned_cache(cache, device)
    layers = map(cache.layers) do layer
        k = fill(NaN32, size(layer.keys))
        v = fill(Inf32, size(layer.values))
        v[1, :, :, :] .= NaN32
        LifeAI.StaticLayerKVCache(device(k), device(v))
    end
    return LifeAI.StaticGPTKVCache(layers, cache.position, cache.batch_size, cache.max_seq_len)
end

function _ch201_check_prefix(; xla)
    model = LifeAI.GPTModel(19, 16, 4, 1; max_seq_len=6, num_kv_heads=2)
    ps, st = Lux.setup(Xoshiro(201), model)
    tokens = [1 3; 2 5; 7 8; 4 1; 9 6; 3 2]
    expected, _ = model(tokens, ps, st)
    prompt = tokens[1:2, :]
    if xla
        decoder = LifeAI.XLAKVDecoder(model, ps, st; batch_size=2, xla_backend="cpu")
        decoder.cache = _ch201_poisoned_cache(decoder.cache, decoder.device)
        _, cache, state = LifeAI.xla_prefill!(decoder, prompt)
    else
        empty = LifeAI.init_static_kv_cache(model; batch_size=2)
        initial = _ch201_poisoned_cache(empty, identity)
        _, cache, state = LifeAI.prefill(model, ps, st, prompt, initial)
    end
    @test isnan(Array(cache.layers[1].values)[1, 1, end, 1])
    compiled = nothing
    for n in 3:size(tokens, 1)
        if xla
            logits, cache, state = LifeAI.xla_decode_step!(decoder, tokens[n, :])
            compiled === nothing && (compiled = decoder.decode_thunk)
            @test decoder.decode_thunk === compiled
        else
            logits, cache, state = LifeAI.decode_step(model, ps, state, tokens[n, :], cache)
        end
        @test Int(cache.position) == n
        @test Array(logits) ≈ expected[:, n:n, :] atol=2f-5 rtol=1f-4
        if n < size(tokens, 1)
            @test isnan(Array(cache.layers[1].values)[1, 1, end, 1])
        end
    end
end

@testset "Static GQA decode overwrites invalid slots up to capacity" begin
    _ch201_check_prefix(; xla=false)
end

if lowercase(get(ENV, "LIFEAI_TEST_XLA", "false")) in ("1", "true", "yes")
    @testset "Tracked GQA position reuses one XLA executable with invalid slots" begin
        _ch201_check_prefix(; xla=true)
    end
end
