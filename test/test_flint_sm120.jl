using CUDA, LifeAI, Random, Test

# Use the public cuBLASLt path as an independent oracle. Every projection
# has a different global scale, including the wider shared expert.
function flint_sm120_fixture(rng, storage, scaling)
    function projection(m, k)
        scale = exp2(Float32(rand(rng,-3:3))) / sqrt(Float32(k))
        w = quantize_nvfp4(CUDA.cu(randn(rng,Float32,m,k) .* scale))
        return prepare_nvfp4_gemm(w; portable_device=storage, activation_scaling=scaling)
    end
    return ntuple(7) do i
        width = i == 7 ? 1024 : 512
        (projection(width,2048), projection(width,2048), projection(2048,width))
    end
end

function flint_sm120_snapshot(projections, x, factors)
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    y = LifeAI._flint_decode_experts(projections,x,factors)
    scratch = ext._native_fp4_context().experts
    return map(a -> reinterpret(UInt32,vec(Array(a))), (scratch.gate_up...,scratch.down...,y))
end

@testset "Flint SM120 grouped expert projections" begin
    CUDA.functional() && native_nvfp4_supported() || error("native NVFP4 required")
    CUDA.allowscalar(false)
    rng = Xoshiro(2026121219)
    supported = CUDA.capability(CUDA.device()) == v"12.0" && CUDA.compiler_version() >= v"12.8"
    for (storage,scaling) in ((:cuda,:token),(:cpu,:global))
        weights = flint_sm120_fixture(rng,storage,scaling)
        try
            inputs = [zeros(Float32,2048,1), fill(-0f0,2048,1), fill(nextfloat(0f0),2048,1),
                randn(rng,Float32,2048,1), randn(rng,Float32,2048,1) .* 1f-5,
                randn(rng,Float32,2048,1) .* 100f0]
            inputs[4][2033] = 1f4
            factors = (0.02f0,0.07f0,0.14f0,0.18f0,0.23f0,0.36f0)
            retained = []
            for input in inputs
                x = CUDA.cu(input)
                selected = (map(i -> weights[i],Tuple(randperm(rng,6)))...,last(weights))
                # A single opt-out must disable grouping for the whole group.
                selected[1][1].grouped_decode = false
                baseline = flint_sm120_snapshot(selected,x,factors)
                selected[1][1].grouped_decode = true
                before = map(w -> native_nvfp4_stats(w).grouped_calls, last(weights))
                actual = flint_sm120_snapshot(selected,x,factors)
                @test all(actual .== baseline)
                @test map(w -> native_nvfp4_stats(w).grouped_calls, last(weights)) ==
                    map(count -> count + Int(supported), before)
                ref = LifeAI._flint_decode_experts_reference(selected,x,factors)
                @test last(actual) == reinterpret(UInt32,vec(Array(ref)))
                output = LifeAI._flint_decode_experts(selected,x,factors)
                push!(retained,(output,last(actual)))
            end
            @test all(reinterpret(UInt32,vec(Array(y))) == bits for (y,bits) in retained)
            xv = CUDA.cu.(inputs[4:end])
            expected = [Array(LifeAI._flint_decode_experts_reference(weights,x,factors)) for x in xv]
            tasks = [@async LifeAI._flint_decode_experts(weights,x,factors) for x in xv]
            for (job,ref) in zip(tasks,expected)
                @test reinterpret(UInt32,Array(fetch(job))) == reinterpret(UInt32,ref)
            end
            stats = flint_native_fp4_stats((; parameters=collect(Iterators.flatten(weights))))
            @test stats.grouped_calls == (supported ? 21*(2length(inputs)+length(xv)) : 0)
            @test stats.native_calls == 21*(4length(inputs)+2length(xv))
            # The shared projection in a different slot invalidates the geometry.
            shifted = (last(weights), Base.front(weights)...)
            prior = native_nvfp4_stats(first(first(weights))).grouped_calls
            ref = LifeAI._flint_decode_experts_reference(shifted,first(xv),factors)
            trial = LifeAI._flint_decode_experts(shifted,first(xv),factors)
            @test reinterpret(UInt32,Array(trial)) == reinterpret(UInt32,Array(ref))
            @test native_nvfp4_stats(first(first(weights))).grouped_calls == prior
            close(weights[2][1])
            @test_throws ArgumentError LifeAI._flint_decode_experts(weights, first(xv), factors)
        finally
            foreach(close, Iterators.flatten(weights))
        end
    end
end
