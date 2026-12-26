using Test
using BFloat16s: BFloat16
using Random: Xoshiro
import LifeAI
import Reactant

# Mirror decode's scalar write position and chunked prefill's vector of
# positions. Both must remain data, not constants in the compiled executable.
function _ch201_bf16_prefix(q, k, v, positions, prior)
    n = size(q, 3)
    limits = n == 1 ? sum(prior) + one(Int32) : prior .+ Int32.(collect(1:n))
    return LifeAI._bf16a_static_attention(q, k, v, positions, limits; scaling=0.5f0)
end

function _ch201_check_bf16_prefix(; xla)
    rng = Xoshiro(201)
    capacity = 8
    for n in (1, 3)
        q = BFloat16.(randn(rng, Float32, 4, 4, n, 1))
        compiled = nothing
        for (offset, pad) in ((2, 0), (4, 1), (capacity - n, 0))
            k = BFloat16.(randn(rng, Float32, 4, 2, capacity, 1))
            v = BFloat16.(randn(rng, Float32, size(k)))
            positions = Int32.(1:capacity)
            positions[1:pad] .= typemax(Int32)
            prior = Int32[offset]

            # Independently truncate the cache for every query. Using the last
            # row's visibility for the softmax would leak future chunk tokens.
            expected = similar(q)
            for row in 1:n
                valid = (pad + 1):(offset + row)
                expected[:, :, row:row, :] = LifeAI._bf16a_attention(
                    q[:, :, row:row, :], k[:, :, valid, :], v[:, :, valid, :];
                    scaling=0.5f0, mask=nothing,
                )
            end
            for hidden in (1:pad, (offset + n + 1):capacity)
                k[:, :, hidden, :] .= BFloat16(NaN)
                v[:, :, hidden, :] .= BFloat16(Inf)
                v[1, :, hidden, :] .= BFloat16(-Inf)
                v[2, :, hidden, :] .= BFloat16(NaN)
            end
            if xla
                qq, kk, vv, pp, nn = map(Reactant.to_rarray, (q, k, v, positions, prior))
                if compiled === nothing
                    compiled = Reactant.@compile _ch201_bf16_prefix(qq, kk, vv, pp, nn)
                end
                actual = Array(compiled(qq, kk, vv, pp, nn))
                @test isequal(Array(kk), k)
                @test isequal(Array(vv), v)
            else
                kk, vv = copy(k), copy(v)
                actual = _ch201_bf16_prefix(q, kk, vv, positions, prior)
                @test isequal(kk, k)
                @test isequal(vv, v)
                if n == 1
                    # A single-token prefill chunk passes a one-element vector.
                    @test LifeAI._bf16a_static_attention(
                        q, k, v, positions, prior .+ one(Int32); scaling=0.5f0,
                    ) == actual
                end
            end
            @test eltype(actual) === BFloat16
            @test all(isfinite, actual)
            @test Float32.(actual) ≈ Float32.(expected) rtol=0.01f0
        end
    end
end

@testset "BF16 static decode and chunked prefill ignore invalid cache slots" begin
    _ch201_check_bf16_prefix(; xla=false)
end

if lowercase(get(ENV, "LIFEAI_TEST_XLA", "false")) in ("1", "true", "yes")
    @testset "Compiled BF16 prefix masks track the XLA write position" begin
        Reactant.set_default_backend(get(ENV, "LIFEAI_XLA_BACKEND", "cpu"))
        _ch201_check_bf16_prefix(; xla=true)
    end
end
