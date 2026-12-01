using Test
using Random
using Zygote
import LifeAI
import Lux
import NNlib

@testset "SuperMimic analytical normalization pullback" begin
    rng = MersenneTwister(721)
    baseline(model, x, parameters, state) = first(Lux.apply(model, x, parameters, state))
    for activation in (NNlib.gelu, NNlib.relu)
        model = Lux.Chain(Lux.Dense(7 => 12), Lux.LayerNorm((12,), activation; dims=1),
            Lux.Dense(12 => 5), Lux.LayerNorm((5,), activation; dims=1), Lux.Dense(5 => 3))
        parameters, state = Lux.setup(rng, model)
        for (layer, parameter) in zip(values(model.layers), values(parameters))
            if layer isa Lux.LayerNorm
                parameter.scale .+= 0.1f0 .* randn(rng, Float32, size(parameter.scale))
                parameter.bias .+= 0.1f0 .* randn(rng, Float32, size(parameter.bias))
            end
        end
        input = randn(rng, Float32, 7, 4)
        target = randn(rng, Float32, 3, 4)
        loss(forward, p, x) = sum(abs2, forward(model, x, p, state) .- target)
        expected = Zygote.withgradient((p, x) -> loss(baseline, p, x), parameters, input)
        actual = Zygote.withgradient((p, x) -> loss(LifeAI.SuperMimic.predict, p, x), parameters, input)
        @test LifeAI.SuperMimic.predict(model, input, parameters, state) == baseline(model, input, parameters, state)
        @test actual.val == expected.val
        @test actual.grad[2] ≈ expected.grad[2] rtol=2f-4 atol=1f-6
        frozen = Zygote.withgradient((p, x) -> loss(LifeAI.SuperMimic.predict_frozen, p, x), parameters, input)
        @test frozen.val == expected.val
        @test frozen.grad[2] ≈ expected.grad[2] rtol=2f-4 atol=1f-6
        if activation === NNlib.gelu
            @test frozen.grad[1] === nothing
        end
        for key in keys(parameters)
            for field in keys(getproperty(parameters, key))
                @test getproperty(getproperty(actual.grad[1], key), field) ≈
                    getproperty(getproperty(expected.grad[1], key), field) rtol=2f-4 atol=2f-6
            end
        end
    end
end
