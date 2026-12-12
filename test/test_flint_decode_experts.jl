using Test, LifeAI, CUDA, Random

CUDA.functional() || error("Flint expert decode tests require a functional GPU")
native_nvfp4_supported() || error("Flint expert decode tests require native NVFP4")
CUDA.allowscalar(false)

flint_expert_bits(x) = reinterpret(UInt32, vec(Array(x)))
function flint_expert_fixture(rng, hidden, widths)
    prepare(m, k) = prepare_nvfp4_gemm(LifeAI._flint_weight_to_device(CUDA.cu,
        quantize_nvfp4(randn(rng, Float32, m, k) ./ sqrt(Float32(k)))))
    return map(width -> (prepare(width, hidden), prepare(width, hidden),
        prepare(hidden, width)), widths)
end

@testset "Flint fused native expert decode" begin
    rng = Xoshiro(20261212)
    # Six routed experts and one wider shared expert, plus padded logical sizes.
    for (hidden, widths) in ((128, (512,512,512,512,512,512,1024)),
            (65, (37,37,37,37,37,37,73)))
        projections = flint_expert_fixture(rng, hidden, widths)
        replacement = flint_expert_fixture(rng, hidden, widths)
        factors = (0.01f0, 0.07f0, 0.13f0, 0.19f0, 0.23f0, 0.37f0)
        inputs = (CUDA.cu(randn(rng, Float32, hidden, 1)),
            CUDA.cu(randn(rng, Float32, hidden, 1)), CUDA.zeros(Float32, hidden, 1))
        retained = Any[]
        snapshots = Vector{UInt32}[]
        try
            for weights in (projections, replacement, projections), input in inputs
                expected = LifeAI._flint_decode_experts_reference(weights, input, factors)
                actual = LifeAI._flint_decode_experts(weights, input, factors)
                @test actual isa CUDA.CuMatrix{Float32}
                @test size(actual) == (hidden, 1)
                @test flint_expert_bits(actual) == flint_expert_bits(expected)
                push!(retained, actual)
                push!(snapshots, copy(flint_expert_bits(actual)))
            end
            # Move the wide expert to a different slot, then restore the old
            # geometry while previous calls may still be queued on this stream.
            switched = (last(projections), Base.front(projections)...)
            a = LifeAI._flint_decode_experts(switched, inputs[1], factors)
            b = LifeAI._flint_decode_experts(projections, inputs[2], factors)
            @test flint_expert_bits(a) == flint_expert_bits(
                LifeAI._flint_decode_experts_reference(switched, inputs[1], factors))
            @test flint_expert_bits(b) == snapshots[2]
            # Julia tasks have separate CUDA streams. Keep all returned arrays alive.
            tasks = [@async LifeAI._flint_decode_experts(weights, input, factors)
                for (weights, input) in zip((projections, replacement), inputs)]
            outputs = fetch.(tasks)
            for (weights, input, output) in zip((projections, replacement), inputs, outputs)
                expected = LifeAI._flint_decode_experts_reference(weights, input, factors)
                @test flint_expert_bits(output) == flint_expert_bits(expected)
            end
            @test all(flint_expert_bits(value) == bits for (value, bits) in zip(retained, snapshots))
            @test_throws DimensionMismatch LifeAI._flint_decode_experts(
                projections, CUDA.zeros(Float32, hidden-1, 1), factors)
            bad = (projections[1][1], projections[1][2], last(projections)[3])
            @test_throws DimensionMismatch LifeAI._flint_decode_experts(
                (bad, Base.tail(projections)...), inputs[1], factors)
            @test_throws ArgumentError LifeAI._flint_decode_experts(projections, inputs[1], Base.front(factors))
            @test_throws ArgumentError LifeAI._flint_decode_experts(
                projections, CUDA.zeros(Float32, hidden, 2), factors)
            close(projections[1][1])
            @test_throws ArgumentError LifeAI._flint_decode_experts(projections, inputs[1], factors)
        finally
            for weights in (projections, replacement), triple in weights, weight in triple
                close(weight)
            end
        end
    end
end
