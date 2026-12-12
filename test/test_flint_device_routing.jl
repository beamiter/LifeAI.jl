using CUDA, LifeAI, Random, Test
using BFloat16s: BFloat16

flint_route_bits(x) = reinterpret(UInt32, vec(Array(x)))
flint_route_snapshot(cache) = [(flint_route_bits(s.key), flint_route_bits(s.value), s.first_position)
    for s in cache.layers]

@testset "Flint device routing matches CPU ranking and normalization" begin
    CUDA.functional() && native_nvfp4_supported() || error("native NVFP4 required")
    CUDA.allowscalar(false)
    ext = Base.get_extension(LifeAI, :LifeAICUDAExt)
    rng = Xoshiro(2026121221)
    raw = hcat(zeros(Float32,256), randn(rng,Float32,256,512),
        randn(rng,Float32,256,256) .* 120f0,
        randn(rng,Float32,256,256) .- 1000f0,
        round.(randn(rng,Float32,256,256)))
    raw[1:6,1] .= Float32[0,-0.0,16,17,19,18]
    logits = CUDA.cu(raw)
    count = size(raw,2)
    for normalize in (true,false)
        ids = CUDA.zeros(Int32,6,count+2)
        factors = CUDA.zeros(Float32,6,count)
        CUDA.@cuda threads=32 blocks=count ext._flint_route_kernel!(ids,factors,logits,normalize,2)
        ref = flint_topk_routing(raw,6; normalize)
        for j in axes(raw,2)
            order = sortperm(ref.expert_ids[:,j])
            ref.expert_ids[:,j] = ref.expert_ids[order,j]
            ref.weights[:,j] = ref.weights[order,j]
        end
        @test Array(ids)[:,2:end-1] == ref.expert_ids
        @test all(iszero,Array(ids)[:,[1,end]])
        @test flint_route_bits(factors) == flint_route_bits(ref.weights)
        # One-token decode uses a vector of factors and writes a single slot.
        f = CUDA.zeros(Float32,6)
        CUDA.@cuda threads=32 blocks=1 ext._flint_route_kernel!(ids,f,logits,normalize,1)
        @test Array(ids)[:,1] == ref.expert_ids[:,1]
        @test flint_route_bits(f) == flint_route_bits(ref.weights[:,1])
    end
    nonfinite = zeros(Float32,256,4)
    nonfinite[256,1], nonfinite[1,2], nonfinite[71,3] = NaN32, Inf32, -Inf32
    ids = CUDA.ones(Int32,6,4)
    factors = CUDA.ones(Float32,6,4)
    bad = CUDA.cu(nonfinite)
    CUDA.@cuda threads=32 blocks=4 ext._flint_route_kernel!(ids,factors,bad,true,1)
    @test Array(ids)[1,:] == [0,0,0,1]
    @test all(iszero,Array(factors)[:,1:3])
    @test Array(ids)[:,4] == collect(1:6)
    tiny = load_hf_flint_quantized(joinpath(@__DIR__,"flint","fixtures","tiny");
        scheme=:nvfp4,device=CUDA.cu)
    @test_throws ArgumentError prepare_flint_device_routing(tiny)
    @test_throws ArgumentError prepare_flint_nvfp4(tiny; grouped_decode=false, device_routing=true)
end

isdefined(@__MODULE__, :flint_route_fixture!) || include(joinpath(@__DIR__,"flint_route_fixture.jl"))

function flint_route_trace(model, parameters, ids)
    state = FlintKVCache(model)
    held = Any[]
    history = Any[]
    for chunk in (ids[1:2], ([id] for id in ids[3:end])...)
        push!(held,hf_flint_forward(model,parameters,chunk; cache=state,cache_capacity=16))
        push!(history,flint_route_snapshot(state))
    end
    return flint_route_bits.(held), history, state.tokens
end

@testset "Flint device experts preserve cache commits and request isolation" begin
    if CUDA.capability(CUDA.device()) == v"12.0" && CUDA.compiler_version() >= v"12.8"
        model = FlintConfig(hidden_size=2048, head_dim=128, num_attention_heads=4, num_key_value_heads=4,
            num_hidden_layers=3, layer_types=["full_attention","sliding_attention","full_attention"],
            sliding_window=3, mlp_only_layers=[0], num_experts=256, num_experts_per_tok=6,
            moe_intermediate_size=512, shared_expert_intermediate_size=1024, decoder_sparse_step=1,
            intermediate_size=64, max_position_embeddings=32, vocab_size=32, bos_token_id=0,
            eos_token_id=[1], pad_token_id=2)
        params = Dict{String,Any}()
        try
            native = flint_route_fixture!(params,model)
            shared = "model.layers.1.mlp.shared_expert.down_proj.weight"
            w = params[shared]
            w.grouped_decode = false
            @test_throws ArgumentError prepare_flint_device_routing(native)
            w.grouped_decode = true
            broken = copy(params)
            delete!(broken,shared)
            @test_throws KeyError prepare_flint_device_routing(merge(native,(parameters=broken,)))
            routed = prepare_flint_device_routing(native)
            p = routed.parameters
            @test routed.nvfp4_device_routing && p !== params
            @test p.slots == [0,1,2]
            @test prepare_flint_device_routing(routed).parameters === p
            @test get(p,shared,nothing) === w
            @test copy(p) isa Dict
            @test_throws ArgumentError delete!(p,shared)
            @test_throws ArgumentError setindex!(p,w,shared)
            ids = [2,9,17,23,3,14,31]
            requests = (ids,reverse(ids))
            expected = [flint_route_trace(model,params,tokens) for tokens in requests]
            tasks = [@async flint_route_trace(model,p,tokens) for tokens in requests]
            @test fetch.(tasks) == expected
            state = FlintKVCache(model)
            hf_flint_forward(model,p,ids[1:4];cache=state,cache_capacity=16,output_logits=false)
            saved = flint_route_snapshot(state)
            gate = params["model.layers.2.mlp.gate.weight"]
            backup = copy(gate)
            fill!(gate,NaN32)
            @test_throws ArgumentError hf_flint_forward(model,p,[ids[5]];cache=state,output_logits=false)
            @test state.tokens == 4 && flint_route_snapshot(state) == saved
            copyto!(gate,backup)
            ref = FlintKVCache(model)
            hf_flint_forward(model,params,ids[1:4];cache=ref,cache_capacity=16,output_logits=false)
            host = hf_flint_forward(model,params,[ids[5]];cache=ref)
            before = native_nvfp4_stats(w).grouped_calls
            device = hf_flint_forward(model,p,[ids[5]];cache=state)
            @test native_nvfp4_stats(w).grouped_calls == before + 1
            @test flint_route_bits(device) == flint_route_bits(host)
            @test state.tokens == 5 && flint_route_snapshot(state) == flint_route_snapshot(ref)
            close(w)
            @test_throws ArgumentError hf_flint_forward(model,p,[ids[6]];cache=state)
            @test state.tokens == 5 && flint_route_snapshot(state) == flint_route_snapshot(ref)
        finally
            for w in values(params)
                w isa AbstractNativeNVFP4Weight && close(w)
            end
        end
    else
        @test_skip "SM120 device expert dispatch requires an SM120 GPU"
    end
end
