module Chapter176DiT

using Test, Random, Lux
using LifeAI: DiT, vit_patchify, vit_unpatchify
using Statistics: mean
using NNlib: swish, gelu, softmax
import Zygote
import Optimisers

const TINY = (; image_size=(4, 9), patch_size=(2, 3), in_channels=2, d_model=8,
              num_heads=2, num_layers=1, time_dim=8, num_classes=3, mlp_ratio=2)

# Give the initially zero projections nontrivial values to exercise the entire network.
function open_gates!(rng, ps)
    for layer in (only(ps.blocks).modulation, ps.final_modulation, ps.head)
        randn!(rng, layer.weight)
        layer.weight .*= 0.2f0
        randn!(rng, layer.bias)
        layer.bias .*= 0.2f0
    end
    return ps
end

# A single example with the fixed dimensions above. Compare to ordinary matrix
# arithmetic so that transposed fields or swapped shift/scale/gate order fail.
function reference_prediction(x, t, label, ps)
    linear(p, x) = p.weight * x .+ p.bias
    function standardize(x)
        z = x .- mean(x; dims=1)
        return z ./ sqrt.(mean(abs2, z; dims=1) .+ 1f-6)
    end
    phases = Float32[1, 0.1, 0.01, 0.001] .* t
    up, down = ps.time_embedding
    time = linear(down, swish.(linear(up, vcat(cos.(phases), sin.(phases)))))
    c = swish.(time + ps.class_embedding.weight[:, label == 0 ? 4 : label])
    pos(i) = Float32[sin(i), sin(0.01i), cos(i), cos(0.01i)]
    positions = hcat((vcat(pos(col), pos(row)) for row in 0:1 for col in 0:2)...)
    z = linear(ps.patch_projection, vit_patchify(x, (2, 3))[:, :, 1]) + positions
    block = only(ps.blocks)
    s1, a1, g1, s2, a2, g2 = eachcol(reshape(linear(block.modulation, c), 8, 6))
    h = standardize(z) .* (1 .+ a1) .+ s1
    attn = block.attn
    q, k, v = map(p -> linear(p, h), (attn.q_proj, attn.k_proj, attn.v_proj))
    values = map((1:4, 5:8)) do rows
        v[rows, :] * softmax(k[rows, :]' * q[rows, :] ./ 2; dims=1)
    end
    z = z .+ g1 .* linear(attn.o_proj, vcat(values...))
    h = standardize(z) .* (1 .+ a2) .+ s2
    up, down = block.mlp
    z = z .+ g2 .* linear(down, gelu.(linear(up, h)))
    shift, scale = eachcol(reshape(linear(ps.final_modulation, c), 8, 2))
    y = linear(ps.head, standardize(z) .* (1 .+ scale) .+ shift)
    return vit_unpatchify(reshape(y, 12, 6, 1), (2, 3), (2, 3))
end

@testset "DiT configuration, time and class contracts" begin
    for invalid in ((; image_size=-1), (; patch_size=true), (; in_channels=0),
                    (; d_model=6), (; num_heads=3), (; num_layers=0), (; time_dim=1),
                    (; num_classes=0), (; num_classes=true), (; mlp_ratio=Inf),
                    (; norm_epsilon=0), (; norm_epsilon=NaN), (; num_layers=typemax(Int)),
                    (; in_channels=typemax(Int)), (; num_classes=typemax(Int)))
        @test_throws ArgumentError DiT(; TINY..., invalid...)
    end
    @test_throws DimensionMismatch DiT(; TINY..., patch_size=2)
    x = zeros(Float32, 4, 9, 2, 2)
    m = DiT(; TINY...)
    ps, st = Lux.setup(Xoshiro(1), m)
    @test_throws ArgumentError m(x, ps, st)
    @test_throws ArgumentError m((nothing, 1), ps, st)
    @test_throws ArgumentError m((x,), ps, st)
    @test_throws ArgumentError m((x, 1, 1, 1), ps, st)
    @test_throws ArgumentError m((Int.(x), 1), ps, st)
    @test_throws ArgumentError m((x[:, :, :, 1:0], 1), ps, st)
    @test_throws DimensionMismatch m((x[:, :, :, 1], 1), ps, st)
    @test_throws DimensionMismatch m((x[:, :, 1:1, :], 1), ps, st)
    @test_throws DimensionMismatch m((reshape(x, 6, 6, 2, 2), 1), ps, st)
    @test_throws DimensionMismatch m((x, [1]), ps, st)
    @test_throws DimensionMismatch m((x, 1, [1]), ps, st)
    @test_throws ArgumentError m((x, [0, 1]), ps, st)
    for invalid in (-1, 4, true, 1.0, [0, 4], [1.0, 2.0])
        @test_throws ArgumentError m((x, 1, invalid), ps, st)
    end
    m = DiT(; TINY..., num_classes=nothing, time_dim=7, num_layers=2)
    ps, st = Lux.setup(Xoshiro(176), m)
    @test isempty(ps.class_embedding)
    @test ps.blocks.layer_1.attn.q_proj.weight != ps.blocks.layer_2.attn.q_proj.weight
    @test_throws ArgumentError m((x, 1, 0), ps, st)
    @test size(first(m((x, 1), ps, st))) == size(x)
end

@testset "DiT adaLN-Zero and full attention" begin
    rng = Xoshiro(176)
    m = DiT(; TINY...)
    ps, st = Lux.setup(rng, m)
    @test Lux.parameterlength(m) == Lux.parameterlength(ps) == 1532
    @test Lux.setup(Xoshiro(176), m) == (ps, st)
    @test isempty(ps.position)
    @test size(st.position.table) == (8, 6)
    @test !only(m.blocks.layers).attn.is_causal
    for layer in (only(ps.blocks).modulation, ps.final_modulation, ps.head)
        @test all(iszero, layer.weight)
        @test all(iszero, layer.bias)
    end
    z, c = randn(rng, Float32, 8, 6, 2), randn(rng, Float32, 8, 2)
    @test first(m.blocks((z, c), ps.blocks, st.blocks)) == (z, c)
    x = randn(rng, Float32, 4, 9, 2, 2)
    t, labels = [1, 17], [0, 3]
    y, next = m((x, t, labels), ps, st)
    @test st == next
    @test y == zero(x)

    open_gates!(rng, ps)
    y, next = m((x, t, labels), ps, st)
    @test st == next
    @test size(y) == size(x)
    @test eltype(y) == Float32
    for b in 1:2
        expected = reference_prediction(x[:, :, :, b], t[b], labels[b], ps)
        @test y[:, :, :, b:b] ≈ expected atol=3f-5
    end
    @test first(m((x, t), ps, st)) == first(m((x, t, 0), ps, st))
    @test first(m((x, 1, 3), ps, st)) == first(m((x, [1, 1], [3, 3]), ps, st))
    for altered in (first(m((x, [3, 17], labels), ps, st)), first(m((x, t, [1, 3]), ps, st)))
        @test maximum(abs, y[:, :, :, 1] - altered[:, :, :, 1]) > 1f-5
        @test y[:, :, :, 2] == altered[:, :, :, 2]
    end
    # A change in the last patch reaches the first patch but no other batch item.
    changed = copy(x)
    changed[end, end, 1, 1] += 10
    altered = first(m((changed, t, labels), ps, st))
    @test !isapprox(y[1:2, 1:3, :, 1], altered[1:2, 1:3, :, 1])
    @test y[:, :, :, 2] == altered[:, :, :, 2]
end

@testset "DiT optimization and gradients through active gates" begin
    rng = Xoshiro(177)
    m = DiT(; TINY...)
    ps, st = Lux.setup(rng, m)
    x = randn(rng, Float32, 4, 9, 2, 2)
    target = randn(rng, Float32, size(x))
    loss(x, p) = mean(abs2, first(m((x, [2, 5], [0, 2]), p, st)) .- target)
    dx, dp = Zygote.gradient(loss, x, ps)
    @test all(iszero, dx)
    @test any(!iszero, dp.head.weight)
    @test all(iszero, dp.patch_projection.weight)
    opt = Optimisers.setup(Optimisers.Descent(0.01f0), ps)
    _, trained = Optimisers.update(opt, ps, dp)
    @test loss(x, trained) < loss(x, ps)

    open_gates!(rng, ps)
    dx, dp = Zygote.gradient(loss, x, ps)
    block = only(dp.blocks)
    @test all(iszero, dp.class_embedding.weight[:, [1, 3]])
    for grad in (dx, dp.patch_projection.weight, dp.time_embedding.layer_1.weight,
                 dp.class_embedding.weight[:, 2], dp.class_embedding.weight[:, 4],
                 block.attn.q_proj.weight, block.mlp.layer_1.weight, block.modulation.weight,
                 dp.final_modulation.weight, dp.head.weight)
        @test all(isfinite, grad)
        @test any(!iszero, grad)
    end
    index = argmax(abs.(dx))
    delta = zeros(Float32, size(x))
    delta[index] = 0.002f0
    numerical = (loss(x + delta, ps) - loss(x - delta, ps)) / (2 * delta[index])
    @test isapprox(dx[index], numerical; rtol=0.02, atol=5f-4)
end

end # module Chapter176DiT
