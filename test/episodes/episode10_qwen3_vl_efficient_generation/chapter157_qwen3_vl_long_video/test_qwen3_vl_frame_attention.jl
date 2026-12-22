using Test, Random, LifeAI
using BFloat16s: BFloat16
@testset "Qwen3-VL independent frame attention" begin
    rng = MersenneTwister(157)
    for T in (Float32, BFloat16), ranges in ([1:4], [1:4, 5:8, 9:12], [1:4, 5:10, 11:16])
        q, k, v = [T.(randn(rng, Float32, 8, 2, last(last(ranges)))) for _ in 1:3]
        reference = hcat(map(ranges) do r
            a, b, c = [reshape(x[:, :, r], 8, 2, length(r), 1) for x in (q,k,v)]
            reshape(LifeAI._qwen3_vl_attention_core(a,b,c; scaling=1f0/sqrt(8f0)),16,length(r))
        end...)
        for budget in (1, 16*1024*1024)
            actual = LifeAI._qwen3_vl_frame_attention(q,k,v,ranges; score_budget_bytes=budget)
            @test actual ≈ reference rtol=(T === BFloat16 ? 0.02 : 1e-6) atol=1e-6
        end
        changed = copy(v)
        changed[:,:,last(ranges)] .= T(7)
        actual = LifeAI._qwen3_vl_frame_attention(q,k,changed,ranges)
        if length(ranges)>1
            @test actual[:,first(ranges)] == reference[:,first(ranges)]
        end
    end
end

if lowercase(get(ENV, "LIFEAI_TEST_CUDA", "false")) in ("1", "true", "yes")
    using CUDA

    @testset "Chapter 157 — BF16 multi-block softmax matches the dense denominator" begin
        rng = MersenneTwister(157)
        capacity = 4104
        q = CuArray(BFloat16.(randn(rng, Float32, 128, 16, 1, 1)))
        k = CuArray(BFloat16.(randn(rng, Float32, 128, 8, capacity, 1)))
        v = CuArray(BFloat16.(randn(rng, Float32, 128, 8, capacity, 1)))
        scratch = LifeAI.init_qwen3_vl_decode_attention_scratch(q;
            head_dim=128, num_attention_heads=16, num_kv_heads=8, capacity)
        storage = pointer(scratch.exponents)
        scaling = 1f0 / sqrt(128f0)
        for seq in (1023, 1024, 1025, 1342, 1344, 1348, 2048, 4097, 1024)
            keys = view(k, :, :, 1:seq, :)
            values = view(v, :, :, 1:seq, :)
            dense = LifeAI._bf16a_attention(q, keys, values; scaling, mask=nothing)
            actual = LifeAI._qwen3_vl_decode_attention!(scratch, q, keys, values; scaling)
            # The old reduction could disagree in Float32 even when the final
            # BF16 context was unchanged. Check both, including short-after-long.
            denominator = sum(scratch.exponents[:, 1:seq, :]; dims=2)
            @test Array(denominator) == Array(scratch.maxima)
            @test Array(dense) == Array(actual)
            @test pointer(scratch.exponents) == storage
        end
    end
end
