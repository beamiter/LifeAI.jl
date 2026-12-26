module Chapter175UNet

using Test, Random, Lux
using LifeAI: UNet
import Optimisers, Zygote

const TINY = (; in_channels=1, base_channels=4, time_dim=8, channel_mults=(1, 2))

@testset "U-Net resolutions, conditioning and independent examples" begin
    rng = Xoshiro(175)
    model = UNet(; TINY...)
    ps, st = Lux.setup(rng, model)
    @test Lux.setup(Xoshiro(175), model) == (ps, st)
    @test Lux.parameterlength(model) == Lux.parameterlength(ps) == 3533
    @test size(ps.core.decoder.skip.weight) == (1, 1, 8, 4)
    input = randn(rng, Float32, 8, 12, 1, 2)
    y, next = model((input, [1, 5]), ps, st)
    @test size(y) == size(input)
    @test eltype(y) === Float32
    @test all(isfinite, y)
    @test next == st
    @test first(model((input, 5), ps, st)) == first(model((input, [5, 5]), ps, st))
    @test first(model((input, [1, 5]), ps, Lux.testmode(st))) ≈ y
    for (i, t) in enumerate((1, 5))
        single, _ = model((input[:, :, :, i:i], t), ps, st)
        @test single ≈ y[:, :, :, i:i] rtol=1f-4 atol=1f-5
    end
    # Changing the time for one example must not affect its neighbor.
    flipped, _ = model((input, [6, 5]), ps, st)
    @test !isapprox(flipped[:, :, :, 1], y[:, :, :, 1])
    @test flipped[:, :, :, 2] == y[:, :, :, 2]
    # Neutralizing every time input should remove all timestep dependence.
    constant = deepcopy(ps)
    fill!(constant.time.layer_1.weight, 0)
    @test first(model((input, 1), constant, st)) == first(model((input, 5), constant, st))

    deeper = UNet(; in_channels=3, base_channels=4, channel_mults=[1, 2, 3],
                  time_dim=7, groups=2)
    p, s = Lux.setup(rng, deeper)
    @test deeper.channel_mults == (1, 2, 3)
    @test deeper.groups == 2
    for shape in ((4, 4, 3, 1), (8, 12, 3, 2))
        output, _ = deeper((randn(rng, Float32, shape), 3), p, s)
        @test size(output) == shape
        @test all(isfinite, output)
    end
    @test_throws DimensionMismatch deeper((zeros(Float32, 8, 10, 3, 1), 2), p, s)

    minimal = UNet(; base_channels=1, channel_mults=(1, 1))
    p, s = Lux.setup(rng, minimal)
    single, _ = minimal((randn(rng, Float64, 2, 2, 1, 1), 1), Lux.f64(p), s)
    @test size(single) == (2, 2, 1, 1)
    @test eltype(single) === Float64
    @test all(isfinite, single)
end

@testset "U-Net rejects malformed inputs and unsafe dimensions" begin
    for options in ((; base_channels=true), (; in_channels=0), (; base_channels=-1),
                    (; channel_mults=()), (; channel_mults=(1,)), (; channel_mults=[1, 0]),
                    (; channel_mults=(1, false)), (; channel_mults=(1, 1.5)),
                    (; groups=0), (; groups=3), (; time_dim=1), (; time_dim=4.5),
                    (; base_channels=typemax(Int)), (; time_dim=typemax(Int)),
                    (; in_channels=typemax(Int)), (; channel_mults=(1, typemax(Int))))
        @test_throws ArgumentError UNet(; TINY..., options...)
    end
    model = UNet(; TINY...)
    ps, st = Lux.setup(Xoshiro(175), model)
    x = ones(Float32, 6, 8, 1, 2)
    @test_throws ArgumentError model(x, ps, st)
    @test_throws ArgumentError model((x, 1, 2), ps, st)
    @test_throws ArgumentError model((UInt8.(x), 1), ps, st)
    @test_throws ArgumentError model((zeros(Float32, 6, 8, 1, 0), 1), ps, st)
    @test_throws DimensionMismatch model((x[:, :, :, 1], 1), ps, st)
    @test_throws DimensionMismatch model((zeros(Float32, 6, 8, 2, 2), 1), ps, st)
    @test_throws DimensionMismatch model((zeros(Float32, 5, 8, 1, 2), 1), ps, st)
    @test_throws DimensionMismatch model((x, [1]), ps, st)
    @test_throws ArgumentError model((x, [2, 0]), ps, st)
    @test_throws ArgumentError model((x, true), ps, st)
end

@testset "U-Net gradients reach both paths and each timestep injection" begin
    model = UNet(; TINY...)
    rng = Xoshiro(175)
    ps, st = Lux.setup(rng, model)
    x = randn(rng, Float32, 8, 12, 1, 2)
    target = randn(rng, Float32, size(x))
    loss(images, params) = sum(abs2, first(model((images, [1, 5]), params, st)) .- target) / length(x)
    dx, grad = Zygote.gradient(loss, x, ps)
    for g in (dx, grad.input.weight, grad.time.layer_1.weight,
              grad.core.encoder.condition.weight, grad.core.down.weight,
              grad.core.inner.condition.weight, grad.core.up.weight,
              grad.core.decoder.condition.weight, grad.core.decoder.skip.weight,
              grad.output.layer_2.weight)
        @test all(isfinite, g)
        @test any(!iszero, g)
    end
    delta = zero(x)
    idx = argmax(abs.(dx))
    delta[idx] = 0.005f0
    numerical = (loss(x + delta, ps) - loss(x - delta, ps)) / (2 * delta[idx])
    @test isapprox(dx[idx], numerical; rtol=0.04, atol=5f-4)
    opt = Optimisers.setup(Optimisers.Descent(1f-4), ps)
    _, updated = Optimisers.update(opt, ps, grad)
    @test loss(x, updated) < loss(x, ps)
end

end
