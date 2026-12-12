# Keep real projection sizes, but share a small pool of packed experts across
# all 256 IDs. Full-checkpoint paired runs use independently stored weights.
function flint_route_fixture!(params, model)
    rng = Xoshiro(2026121222)
    pool = Dict{Tuple{Int,String},Any}()
    shapes = flint_expected_tensor_shapes(model)
    for name in sort!(collect(keys(shapes)))
        shape = shapes[name]
        if LifeAI._flint_quantizable(name)
            expert = match(r"\.experts\.(\d+)\.(\w+)_proj\.weight$",name)
            key = expert === nothing ? (-1,name) :
                (parse(Int,expert[1]) % 9,String(expert[2]))
            params[name] = get!(pool,key) do
                input = randn(rng,Float32,shape) ./ sqrt(Float32(shape[2]))
                prepare_nvfp4_gemm(quantize_nvfp4(CUDA.cu(input)); activation_scaling=:token)
            end
        elseif endswith(name,"softmax_offset") || endswith(name,"mlp.gate.weight")
            params[name] = CUDA.cu(randn(rng,Float32,shape) ./ sqrt(Float32(last(shape))))
        else
            params[name] = CUDA.CuArray(BFloat16.(randn(rng,Float32,shape)))
        end
    end
    return (; model, parameters=params, nvfp4_backend=:native)
end
