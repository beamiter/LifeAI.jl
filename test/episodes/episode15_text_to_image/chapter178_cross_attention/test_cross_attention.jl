module Chapter178CrossAttention

using Test, Random, Lux
using LifeAI: CrossAttention
import Zygote, Optimisers

# Independent single-example oracle. Remove the invisible keys completely,
# form each head's matrix with plain multiplication and normalize by hand.
function reference(q, text, valid, ps)
    dense(p, x) = p.weight * x .+ p.bias
    visible = text[:, valid]
    query = dense(ps.q_proj, q)
    key = dense(ps.k_proj, visible)
    value = dense(ps.v_proj, visible)
    heads = map((1:4, 5:8)) do rows
        logits = key[rows, :]' * query[rows, :] ./ 2
        weights = exp.(logits .- maximum(logits; dims=1))
        value[rows, :] * (weights ./ sum(weights; dims=1))
    end
    return dense(ps.o_proj, vcat(heads...))
end

@testset "Rectangular cross-attention with independent context widths" begin
    rng = Xoshiro(178)
    layer = CrossAttention(8, 5, 2)
    ps, st = Lux.setup(rng, layer)
    @test Lux.parameterlength(layer) == Lux.parameterlength(ps) == 240
    @test Lux.setup(Xoshiro(178), layer) == (ps, st)
    for projection in values(ps)
        randn!(rng, projection.bias)
    end
    q = randn(rng, Float32, 8, 3, 2)
    context = randn(rng, Float32, 5, 4, 2)
    visible = Bool[1 0; 1 1; 0 1; 0 1]
    y, state = layer((q, context, visible), ps, st)
    @test size(y) == size(q)
    @test eltype(y) === Float32
    @test state == st
    for b in 1:2
        expected = reference(q[:, :, b], context[:, :, b], visible[:, b], ps)
        @test y[:, :, b] ≈ expected atol=2f-5
    end
    unmasked = first(layer((q, context), ps, st))
    @test first(layer((q, context, nothing), ps, st)) == unmasked
    @test first(layer((q, context, trues(4, 2)), ps, st)) ≈ unmasked
    @test first(layer((q, context, BitMatrix(visible)), ps, st)) ≈ y
    @test !isapprox(y, unmasked)

    # A single visible key makes every query read exactly the same value.
    last = falses(4, 2)
    last[end, :] .= true
    single = first(layer((q, context, last), ps, st))
    for b in 1:2
        v = ps.v_proj.weight * context[:, end, b] + ps.v_proj.bias
        expected = ps.o_proj.weight * v + ps.o_proj.bias
        @test single[:, :, b] ≈ repeat(expected, 1, 3) atol=2f-5
    end
    modified = copy(context)
    modified[:, end, 2] .+= 3
    changed = first(layer((q, modified, visible), ps, st))
    @test changed[:, :, 1] == y[:, :, 1]
    @test !isapprox(changed[:, :, 2], y[:, :, 2])

    bare = CrossAttention(8, 5, 2; use_bias=false)
    bare_ps, bare_st = Lux.setup(rng, bare)
    @test Lux.parameterlength(bare) == Lux.parameterlength(bare_ps) == 208
    @test iszero(first(bare((q, zero(context)), bare_ps, bare_st)))
    double = first(layer((Float64.(q), Float64.(context), visible), Lux.f64(ps), st))
    @test eltype(double) === Float64
    @test double ≈ Float64.(y) atol=2e-5
end

@testset "Large Float16 attention logits" begin
    layer = CrossAttention(2, 2, 1; use_bias=false)
    ps, st = Lux.setup(Xoshiro(178), layer)
    ps = Lux.f16(ps)
    for projection in values(ps)
        projection.weight .= Float16[1 0; 0 1]
    end
    # 2 * 400^2 / √2 cannot be represented by Float16. Dot products and
    # softmax run in Float32 before the result returns to projection precision.
    q = fill(Float16(400), 2, 1, 1)
    x = cat(q, -q; dims=2)
    y, _ = layer((q, x), ps, st)
    @test eltype(y) === Float16
    @test y == q
end

@testset "Mask isolation, input gradients and trainable projections" begin
    rng = Xoshiro(179)
    layer = CrossAttention(8, 5, 2)
    ps, st = Lux.setup(rng, layer)
    q = randn(rng, Float32, 8, 3, 2)
    x = randn(rng, Float32, 5, 4, 2)
    valid = Bool[1 0; 1 1; 0 1; 0 1]
    target = randn(rng, Float32, size(q))
    padded = ifelse.(reshape(valid, 1, 4, 2), x, NaN32)
    predict(a, b, p) = first(layer((a, b, valid), p, st))
    loss(a, b, p) = sum(abs2, predict(a, b, p) .- target) / length(target)
    @test predict(q, x, ps) == predict(q, padded, ps)
    dq, dx, dp = Zygote.gradient(loss, q, padded, ps)
    for g in (dq, dx, dp.q_proj.weight, dp.k_proj.weight, dp.v_proj.weight, dp.o_proj.weight)
        @test all(isfinite, g)
        @test any(!iszero, g)
    end
    for b in 1:2, k in 1:4
        @test iszero(dx[:, k, b]) == !valid[k, b]
    end
    index = argmax(abs.(dx))
    delta = zero(x)
    delta[index] = 0.002f0
    fd = (loss(q, x + delta, ps) - loss(q, x - delta, ps)) / (2 * delta[index])
    @test dx[index] ≈ fd rtol=0.01 atol=2f-4
    opt = Optimisers.setup(Optimisers.Descent(0.001f0), ps)
    _, updated = Optimisers.update(opt, ps, dp)
    @test loss(q, x, updated) < loss(q, x, ps)
end

@testset "Cross-attention rejects malformed shapes and empty prompts" begin
    for args in ((0, 5, 2), (8, -1, 2), (8, 5, 0), (8, 5, 3),
                 (true, 5, 1), (8, false, 2), (8, 5, 2.0),
                 (8, typemax(Int), 1), (big(typemax(Int)) + 1, 5, 1))
        @test_throws ArgumentError CrossAttention(args...)
    end
    @test_throws ArgumentError CrossAttention(8, 5, 2; use_bias=0)
    layer = CrossAttention(8, 5, 2)
    ps, st = Lux.setup(Xoshiro(180), layer)
    q, x = zeros(Float32, 8, 3, 2), zeros(Float32, 5, 4, 2)
    for data in (q, (q,), (q, x, nothing, nothing), (q, Int.(x)),
                 (q, x[:, 1:0, :]), (q[:, :, 1:0], x[:, :, 1:0]),
                 (q, x, ones(Int, 4, 2)), (q, x, trues(4)),
                 (q, x, Bool[1 0; 1 0; 1 0; 1 0]))
        @test_throws ArgumentError layer(data, ps, st)
    end
    for data in ((q[:, :, 1], x), (q[1:7, :, :], x), (q, x[1:4, :, :]),
                 (q, x[:, :, 1:1]), (q, x, trues(2, 4)), (q, x, trues(4, 1)))
        @test_throws DimensionMismatch layer(data, ps, st)
    end
end

end
