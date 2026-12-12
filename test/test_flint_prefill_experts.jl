using CUDA, LifeAI, Random, Test

CUDA.functional() && native_nvfp4_supported() || error("Flint expert prefill requires native NVFP4")
CUDA.allowscalar(false)
const _FlintPrefillExt = Base.get_extension(LifeAI, :LifeAICUDAExt)

function flint_prefill_fixture(rng, hidden, width; scaling=:token)
    parameters = Dict{String,Any}()
    for base in ("experts.0.", "experts.1.", "experts.2.", "experts.3.", "shared_expert.")
        inner = base == "shared_expert." ? 2width : width
        for (name, rows, cols) in (("gate",inner,hidden), ("up",inner,hidden), ("down",hidden,inner))
            host = quantize_nvfp4(randn(rng, Float32, rows, cols) ./ sqrt(Float32(cols)))
            parameters[base * name * "_proj.weight"] = prepare_nvfp4_gemm(
                LifeAI._flint_weight_to_device(CUDA.cu, host); activation_scaling=scaling)
        end
    end
    return parameters
end

function flint_prefill_sample(rng, hidden, n)
    # Expert 1 sees every token, expert 2 is empty and expert 4 sees one.
    # Reverse the rank of the common expert on alternating tokens.
    ids = [isodd(t+r) ? 1 : t == 2 ? 4 : 3 for r in 1:2, t in 1:n]
    weights = rand(rng, Float32, size(ids))
    weights[1,1] = 0f0
    weights[:,2] .= (0.37f0, 0.63f0)
    host = randn(rng, Float32, hidden, n)
    host[:,1] .= 0f0
    host[:,2] .*= 1000f0
    host[:,3] .*= 0.0001f0
    return CUDA.cu(host), (; expert_ids=ids, weights)
end

@testset "Flint native prefill expert dispatch" begin
    rng = Xoshiro(2026121202)
    for (hidden, width, scaling) in ((128, 64, :token), (68, 36, :token),
            (65, 37, :token), (64, 32, :global))
        parameters = flint_prefill_fixture(rng, hidden, width; scaling)
        try
            inputs = [flint_prefill_sample(rng, hidden, n) for n in (3, 129, 257, 8)]
            expected = [Array(LifeAI._flint_prefill_experts_reference(parameters, "", x, routes, 4))
                for (x,routes) in inputs]
            outputs = Any[]
            for (i,(x,routes)) in enumerate(inputs)
                n = size(x,2)
                plan = _FlintPrefillExt._flint_prefill_routes(routes, 4, n)
                @test plan.capacity == n
                @test plan.ends == [n,n,2n-1,2n]
                @test first.(plan.packet[1:n]) == collect(1:n)
                @test plan.packet[end] == (Int32(2), routes.weights[2,2])
                @test all(isfinite, expected[i])
                old = Array(x)
                prior = flint_native_fp4_stats((;parameters)).native_calls
                output = LifeAI._flint_prefill_experts(parameters, "", x, routes, 4)
                @test flint_native_fp4_stats((;parameters)).native_calls - prior == 12
                @test Array(x) == old
                push!(outputs, output)
            end
            # Outputs must survive workspace reuse and changes in active width.
            for (actual, ref) in zip(outputs, expected)
                @test reinterpret(UInt32, Array(actual)) == reinterpret(UInt32, ref)
            end
            if scaling === :token && hidden == 128
                tasks = [@async LifeAI._flint_prefill_experts(parameters, "", x, routes, 4)
                    for (x,routes) in inputs]
                for (task, ref) in zip(tasks, expected)
                    @test reinterpret(UInt32, Array(fetch(task))) == reinterpret(UInt32, ref)
                end
                x, routes = first(inputs)
                repeated = merge(routes, (; expert_ids=ones(Int, size(routes.expert_ids))))
                @test_throws ArgumentError LifeAI._flint_prefill_experts(parameters, "", x, repeated, 4)
                @test_throws DimensionMismatch _FlintPrefillExt._flint_prefill_routes(routes, 4, 2)
                close(parameters["experts.2.down_proj.weight"])
                @test_throws ArgumentError LifeAI._flint_prefill_experts(parameters, "", x, routes, 4)
            end
        finally
            foreach(close, values(parameters))
        end
    end
end
