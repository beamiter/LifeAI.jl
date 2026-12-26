module Chapter183TextUNet

using Test, Random, Lux, Statistics
using LifeAI: TextUNet
import Zygote, Optimisers

const TINY = (; image_size=(4, 6), in_channels=2, context_dim=5, base_channels=4,
              channel_mults=(1, 2), num_heads=2, time_dim=8)

function fixture()
    rng = Xoshiro(183)
    model = TextUNet(; TINY...)
    ps, st = Lux.setup(rng, model)
    x = randn(rng, Float32, 4, 6, 2, 2)
    tokens = randn(rng, Float32, 5, 4, 2)
    mask = Bool[1 1; 1 0; 0 1; 0 1]
    return model, ps, st, x, tokens, mask
end

@testset "Time, text and independent U-Net samples" begin
    model, ps, st, x, tokens, mask = fixture()
    time = [2, 4]
    condition = (; tokens, mask)
    y, next = model((x, time, condition), ps, st)
    @test size(y) == size(x)
    @test eltype(y) === Float32
    @test all(isfinite, y)
    @test st == next
    @test Lux.setup(Xoshiro(183), model) == (ps, st)
    @test Lux.parameterlength(model) == Lux.parameterlength(ps) == 4654
    @test !model.core.inner.spatial.layers.layer_2.attn.is_causal
    # The bottom grid has two rows and three columns in row-major order.
    table = st.core.inner.spatial.layer_1.table
    @test size(table) == (8, 6)
    @test table[1:4, 1] == table[1:4, 4]
    @test table[5:8, 1] == table[5:8, 3]
    @test table[1, 2] ≈ sin(1f0)
    @test table[5, 4] ≈ sin(1f0)
    predict(t, c) = first(model((x, t, (; tokens=c, mask)), ps, st))
    @test predict(2, tokens) == predict([2, 2], tokens)
    changed_time = predict([5, 4], tokens)
    @test !isapprox(y[:, :, :, 1], changed_time[:, :, :, 1])
    @test y[:, :, :, 2] == changed_time[:, :, :, 2]
    changed = copy(tokens)
    changed[1, 1, 2] += 2
    changed_text = predict(time, changed)
    @test y[:, :, :, 1] == changed_text[:, :, :, 1]
    @test !isapprox(y[:, :, :, 2], changed_text[:, :, :, 2])
    padded = ifelse.(reshape(mask, 1, 4, 2), tokens, NaN32)
    @test predict(time, padded) == y
    for i in 1:2
        compact = (; tokens=tokens[:, mask[:, i], i:i], mask=nothing)
        single, _ = model((x[:, :, :, i:i], time[i], compact), ps, Lux.testmode(st))
        @test single ≈ y[:, :, :, i:i] atol=2f-5 rtol=1f-4
    end
    # Two downsamplings reach a single spatial token, with three latent channels.
    deep = TextUNet(; TINY..., image_size=4, channel_mults=[1, 2, 2],
                    in_channels=3, groups=2, time_dim=7)
    p, s = Lux.setup(Xoshiro(183), deep)
    @test deep.channel_mults == (1, 2, 2)
    output, _ = deep((ones(Float32, 4, 4, 3, 2), time, condition), p, s)
    @test size(output) == (4, 4, 3, 2)
    @test all(isfinite, output)
end

@testset "Decoder injects the masked mean when attention is uniform" begin
    model, ps, st, x, tokens, mask = fixture()
    block = model.core.decoder
    p, s = ps.core.decoder, st.core.decoder
    # The skip projection maps eight channels back to four.
    joined = repeat(x, 1, 1, 4, 1)
    time = zeros(Float32, 8, 2)
    residual, _ = block.residual((joined, time), p.residual, s.residual)
    a = p.cross_attn
    fill!(a.q_proj.weight, 0)
    fill!(a.q_proj.bias, 0)
    y, _ = block((joined, (time, (; tokens, mask))), p, s)
    for i in 1:2
        average = vec(mean(tokens[:, mask[:, i], i]; dims=2))
        value = a.v_proj.weight * average + vec(a.v_proj.bias)
        update = a.o_proj.weight * value + vec(a.o_proj.bias)
        expected = residual[:, :, :, i] .+ reshape(update, 1, 1, 4)
        @test y[:, :, :, i] ≈ expected atol=5f-6
    end
end

@testset "Text U-Net constructor and input contracts" begin
    for options in ((; context_dim=0), (; context_dim=true), (; context_dim=typemax(Int)),
                    (; num_heads=3), (; num_heads=false), (; groups=3), (; base_channels=3, num_heads=1),
                    (; channel_mults=(1,)), (; channel_mults=(1, -2)), (; time_dim=1),
                    (; in_channels=0), (; image_size=0), (; image_size=(2, typemax(Int)-1)))
        @test_throws ArgumentError TextUNet(; TINY..., options...)
    end
    @test_throws DimensionMismatch TextUNet(; TINY..., image_size=(6, 5))
    model, ps, st, x, tokens, mask = fixture()
    cond = (; tokens, mask)
    @test_throws ArgumentError model(x, ps, st)
    @test_throws ArgumentError model((x, 1), ps, st)
    @test_throws ArgumentError model((x, 1, tokens), ps, st)
    @test_throws ArgumentError model((x, 1, (; tokens)), ps, st)
    @test_throws ArgumentError model((zeros(Int, size(x)), 1, cond), ps, st)
    @test_throws DimensionMismatch model((x[1:2, :, :, :], 1, cond), ps, st)
    @test_throws DimensionMismatch model((x[:, :, 1:1, :], 1, cond), ps, st)
    @test_throws DimensionMismatch model((x, [1], cond), ps, st)
    @test_throws ArgumentError model((x, [0, 1], cond), ps, st)
    @test_throws DimensionMismatch model((x, 1, (; tokens=tokens[1:4, :, :], mask)), ps, st)
    @test_throws DimensionMismatch model((x, 1, (; tokens=tokens[:, :, 1:1], mask)), ps, st)
    @test_throws DimensionMismatch model((x, 1, (; tokens, mask=mask[1:3, :])), ps, st)
    @test_throws ArgumentError model((x, 1, (; tokens, mask=Int.(mask))), ps, st)
    mask[:, 2] .= false
    @test_throws ArgumentError model((x, 1, cond), ps, st)
end

@testset "Denoising gradients and a parameter update" begin
    model, ps, st, x, tokens, mask = fixture()
    target = randn(Xoshiro(184), Float32, size(x))
    loss(x, c, p) = mean(abs2, first(model((x, [2, 4], (; tokens=c, mask)), p, st)) .- target)
    dx, dc, dp = Zygote.gradient(loss, x, tokens, ps)
    for gradient in (dx, dc, dp.input.weight, dp.time.layer_1.weight,
                     dp.core.encoder.residual.condition.weight, dp.core.encoder.cross_attn.q_proj.weight,
                     dp.core.down.weight, dp.core.inner.spatial.layer_2.attn.q_proj.weight,
                     dp.core.inner.cross_attn.k_proj.weight, dp.core.up.weight,
                     dp.core.decoder.residual.skip.weight, dp.core.decoder.cross_attn.v_proj.weight,
                     dp.output.layer_2.weight)
        @test all(isfinite, gradient)
        @test any(!iszero, gradient)
    end
    for i in 1:2
        @test all(iszero, dc[:, .!mask[:, i], i])
        @test any(!iszero, dc[:, mask[:, i], i])
    end
    delta = zero(tokens)
    index = argmax(abs.(dc))
    delta[index] = 0.005f0
    difference = (loss(x, tokens + delta, ps) - loss(x, tokens - delta, ps)) / (2delta[index])
    @test dc[index] ≈ difference atol=5f-4 rtol=0.04
    opt = Optimisers.setup(Optimisers.Descent(1f-4), ps)
    _, updated = Optimisers.update(opt, ps, dp)
    @test loss(x, tokens, updated) < loss(x, tokens, ps)
end

end
