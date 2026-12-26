module Chapter180TextDiT

using Test, Random, Lux
using LifeAI: TextDiT
using Statistics: mean
import Zygote, Optimisers

const TINY = (; image_size=(4, 9), patch_size=(2, 3), in_channels=2, d_model=8,
              num_heads=2, num_layers=1, time_dim=8, context_dim=5, mlp_ratio=2)

@testset "TextDiT shape and condition contracts" begin
    for invalid in ((; image_size=-1), (; patch_size=true), (; in_channels=0),
                    (; context_dim=0), (; context_dim=true), (; context_dim=nothing),
                    (; context_dim=typemax(Int)), (; num_layers=typemax(Int)),
                    (; d_model=6), (; num_heads=3), (; num_layers=0), (; time_dim=1),
                    (; mlp_ratio=Inf), (; norm_epsilon=NaN))
        @test_throws ArgumentError TextDiT(; TINY..., invalid...)
    end
    @test_throws DimensionMismatch TextDiT(; TINY..., patch_size=2)
    model = TextDiT(; TINY...)
    ps, st = Lux.setup(Xoshiro(180), model)
    @test Lux.parameterlength(model) == Lux.parameterlength(ps) == 1740
    @test Lux.setup(Xoshiro(180), model) == (ps, st)
    @test !only(model.blocks.layers).attn.is_causal
    @test size(only(ps.blocks).cross_attn.k_proj.weight) == (8, 5)
    x = zeros(Float32, 4, 9, 2, 2)
    tokens = zeros(Float32, 5, 4, 2)
    mask = trues(4, 2)
    text = (; tokens, mask)
    @test_throws ArgumentError model(x, ps, st)
    @test_throws ArgumentError model((x, 1), ps, st)
    @test_throws ArgumentError model((x, 1, text, 1), ps, st)
    @test_throws ArgumentError model((x, 1, nothing), ps, st)
    @test_throws ArgumentError model((x, 1, (; tokens)), ps, st)
    @test_throws ArgumentError model((Int.(x), 1, text), ps, st)
    @test_throws ArgumentError model((x, 0, text), ps, st)
    @test_throws DimensionMismatch model((x, [2], text), ps, st)
    @test_throws DimensionMismatch model((x[:, :, 1:1, :], 2, text), ps, st)
    for bad in ((; tokens=Int.(tokens), mask), (; tokens, mask=Int.(mask)),
                (; tokens, mask=falses(4, 2)))
        @test_throws ArgumentError model((x, 1, bad), ps, st)
    end
    for bad in ((; tokens, mask=trues(2, 4)), (; tokens=tokens[1:3, :, :], mask),
                (; tokens=tokens[:, :, 1:1], mask=nothing))
        @test_throws DimensionMismatch model((x, 1, bad), ps, st)
    end
end

@testset "Every block attends to its own example's visible tokens" begin
    rng = Xoshiro(180)
    model = TextDiT(; TINY..., num_layers=2)
    ps, st = Lux.setup(rng, model)
    @test ps.blocks.layer_1.cross_attn.v_proj.weight != ps.blocks.layer_2.cross_attn.v_proj.weight
    x = randn(rng, Float32, 4, 9, 2, 2)
    tokens = randn(rng, Float32, 5, 4, 2)
    t = [3, 17]
    mask = Bool[1 1; 1 0; 0 1; 0 1]
    y, state = model((x, t, (; tokens, mask)), ps, st)
    @test state == st
    @test size(y) == size(x)
    @test eltype(y) === Float32
    @test all(isfinite, y)
    @test any(!iszero, y)
    # Remove masked keys entirely and run each prompt as a separate batch.
    for b in axes(x, 4)
        visible = (; tokens=tokens[:, mask[:, b], b:b], mask=nothing)
        separate, _ = model((x[:, :, :, b:b], t[b], visible), ps, st)
        @test separate ≈ y[:, :, :, b:b] atol=2f-6
    end
    poisoned = ifelse.(reshape(mask, 1, 4, 2), tokens, NaN32)
    @test first(model((x, t, (; tokens=poisoned, mask)), ps, st)) == y
    changed = copy(tokens)
    changed[:, 1, 1] .+= 3f0
    for altered in (first(model((x, t, (; tokens=changed, mask)), ps, st)),
                    first(model((x, [9, 17], (; tokens, mask)), ps, st)))
        @test !isapprox(altered[:, :, :, 1], y[:, :, :, 1])
        @test altered[:, :, :, 2] == y[:, :, :, 2]
    end
end

@testset "Uniform cross-attention adds the projected visible-token mean" begin
    rng = Xoshiro(182)
    block = only(TextDiT(; TINY...).blocks.layers)
    ps, st = Lux.setup(rng, block)
    # Disable the other residual branches and force equal attention scores.
    for layer in (ps.attn.o_proj, ps.mlp.layer_2, ps.cross_attn.q_proj)
        fill!(layer.weight, 0)
        fill!(layer.bias, 0)
    end
    h = randn(rng, Float32, 8, 6, 2)
    time = randn(rng, Float32, 8, 2)
    tokens = randn(rng, Float32, 5, 4, 2)
    mask = Bool[1 1; 1 0; 0 1; 0 1]
    text = (; tokens, mask)
    (out, t, c), _ = block((h, time, text), ps, st)
    @test t == time && c == text
    value, proj = ps.cross_attn.v_proj, ps.cross_attn.o_proj
    for b in axes(h, 3)
        visible = mean(tokens[:, mask[:, b], b]; dims=2)
        message = proj.weight * (value.weight * visible .+ value.bias) .+ proj.bias
        @test out[:, :, b] ≈ h[:, :, b] .+ message atol=2f-6
    end
end

@testset "Image, text and parameter gradients on the first update" begin
    rng = Xoshiro(181)
    model = TextDiT(; TINY...)
    ps, st = Lux.setup(rng, model)
    x = randn(rng, Float32, 4, 9, 2, 2)
    target = randn(rng, Float32, size(x))
    tokens = randn(rng, Float32, 5, 4, 2)
    mask = Bool[1 1; 1 0; 0 1; 0 1]
    function loss(x, words, p)
        prediction, _ = model((x, [2, 4], (; tokens=words, mask)), p, st)
        return mean(abs2, prediction .- target)
    end
    dx, dc, dp = Zygote.gradient(loss, x, tokens, ps)
    block = only(dp.blocks)
    for grad in (dx, dc, dp.time_embedding.layer_1.weight, dp.patch_projection.weight,
                 block.attn.q_proj.weight, block.mlp.layer_1.weight, block.modulation.weight,
                 block.cross_attn.q_proj.weight, block.cross_attn.k_proj.weight,
                 block.cross_attn.v_proj.weight, block.cross_attn.o_proj.weight,
                 dp.final_modulation.weight, dp.head.weight)
        @test all(isfinite, grad)
        @test any(!iszero, grad)
    end
    for b in axes(x, 4)
        @test all(iszero, dc[:, .!mask[:, b], b])
    end
    index = argmax(abs.(dc))
    delta = zero(tokens)
    delta[index] = 0.01f0
    numerical = (loss(x, tokens + delta, ps) - loss(x, tokens - delta, ps)) / (2 * delta[index])
    @test isapprox(dc[index], numerical; rtol=0.03, atol=3f-5)
    opt = Optimisers.setup(Optimisers.Descent(0.01f0), ps)
    _, updated = Optimisers.update(opt, ps, dp)
    @test loss(x, tokens, updated) < loss(x, tokens, ps)
end

end
