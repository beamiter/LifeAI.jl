using CUDA, Test, LifeAI, Random
using BFloat16s: BFloat16

CUDA.functional() && native_nvfp4_supported() || error("native Flint workspace tests require Blackwell")
CUDA.allowscalar(false)

flint_workspace_bits(x) = reinterpret(UInt32, vec(Array(x)))

@testset "Flint projection and split-K storage is private to one decode" begin
    rng = Xoshiro(2026121215)
    config = FlintConfig(hidden_size=64, head_dim=128, num_attention_heads=4,
        num_key_value_heads=4, num_hidden_layers=2, layer_types=["full_attention","sliding_attention"],
        max_position_embeddings=8192, sliding_window=513)
    base = "model.layers.0.self_attn."
    prepare(m,n) = prepare_nvfp4_gemm(LifeAI._flint_weight_to_device(CUDA.cu,
        quantize_nvfp4(randn(rng, Float32, m,n) ./ sqrt(Float32(n)))); activation_scaling=:token)
    params = Dict{String,Any}(base * kind * "_proj.weight" => prepare(512,64)
        for kind in ("q","k","v"))
    params[base*"o_proj.weight"] = prepare(64,512)
    params[base*"softmax_offset"] = CUDA.cu(randn(rng,Float32,4))
    for name in ("q_norm.weight","k_norm.weight")
        params[base*name] = CUDA.CuArray(BFloat16.(randn(rng, Float32,128)))
    end
    try
        x = CUDA.cu(randn(rng,Float32,64,1))
        ws = LifeAI._flint_decode_workspace(config, params, x, 2048)
        @test ws !== nothing
        @test size(ws.partials) == (130,4,1,17)
        @test LifeAI._flint_decode_workspace(config, params, hcat(x,x), 2048) === nothing
        buffers = (ws.qkv..., ws.output, ws.partials)
        addresses = map(pointer, buffers)
        @test allunique(addresses)
        second = LifeAI._flint_decode_workspace(config, params, x, 2048)
        @test isempty(intersect(addresses, map(pointer, (second.qkv...,second.output,second.partials))))
        for (layer,position) in ((1,2048),(2,2048),(1,0),(2,512),(1,127),(1,128),(2,2))
            keep = layer == 1 ? position : min(512, position)
            past = keep == 0 ? nothing : (key=CUDA.cu(randn(rng,Float32,128,4,keep)),
                value=CUDA.cu(randn(rng,Float32,128,4,keep)), first_position=position-keep)
            input = CUDA.cu(randn(rng,Float32,64,1))
            expected, old = LifeAI._flint_attention(config,params,base,input,layer,past,position)
            output, state = LifeAI._flint_attention(config,params,base,input,layer,past,position; workspace=ws)
            @test output === ws.output
            @test flint_workspace_bits(output) == flint_workspace_bits(expected)
            @test state.first_position == old.first_position
            @test state.end_slot == old.end_slot
            # Poison every temporary after enqueue. Returned KV never borrows them.
            foreach(buf -> fill!(buf,NaN32), buffers)
            @test flint_workspace_bits(state.key) == flint_workspace_bits(old.key)
            @test flint_workspace_bits(state.value) == flint_workspace_bits(old.value)
            @test map(pointer,buffers) == addresses
        end
        # An externally supplied history longer than the sliding window uses
        # the concatenation fallback. It must not borrow the temporary V.
        past = (key=CUDA.cu(randn(rng,Float32,128,4,520)),
            value=CUDA.cu(randn(rng,Float32,128,4,520)), first_position=0)
        expected, old = LifeAI._flint_attention(config,params,base,x,2,past,520)
        output, state = LifeAI._flint_attention(config,params,base,x,2,past,520; workspace=ws)
        @test flint_workspace_bits(output) == flint_workspace_bits(expected)
        foreach(buf -> fill!(buf,NaN32), buffers)
        @test flint_workspace_bits(state.key) == flint_workspace_bits(old.key)
        @test flint_workspace_bits(state.value) == flint_workspace_bits(old.value)
        # A separate query is read-only even when a workspace is supplied.
        query = CUDA.cu(randn(rng, Float32, 128,4,1))
        query_copy = Array(query)
        sinks = params[base*"softmax_offset"]
        y = LifeAI._flint_attention_long(query,past.key,past.value,sinks,0,519,0;workspace=ws)
        @test pointer(y) == pointer(ws.qkv[1])
        @test Array(query) == query_copy
        short = LifeAI._flint_decode_workspace(config,params,x,0)
        ordinary = LifeAI._flint_attention_long(query,past.key,past.value,sinks,0,519,0;workspace=short)
        @test pointer(ordinary) != pointer(short.qkv[1])
        @test flint_workspace_bits(y) == flint_workspace_bits(ordinary)
        @test_throws DimensionMismatch LifeAI._flint_attention(config,params,base,
            CUDA.zeros(Float32,65,1),1,nothing,0;workspace=ws)
        close(params[base*"v_proj.weight"])
        @test_throws ArgumentError LifeAI._flint_attention(config,params,base,x,1,nothing,0;workspace=ws)
    finally
        for w in values(params)
            w isa AbstractNativeNVFP4Weight && close(w)
        end
    end
end

@testset "Flint native decode retains logits and committed KV across failures" begin
    path = joinpath(@__DIR__, "flint", "fixtures", "tiny")
    for scaling in (:token, :global)
        native = prepare_flint_nvfp4(load_hf_flint_quantized(path; scheme=:nvfp4,device=CUDA.cu);
            activation_scaling=scaling)
        model, params = native.model, native.parameters
        try
            function run_tokens(ids, request_cache)
                [hf_flint_forward(model,params,[id]; cache=request_cache,cache_capacity=16) for id in ids]
            end
            ids = [1,3,5,7,9,11,13,15]
            cache = FlintKVCache(model)
            a = hf_flint_forward(model,params,ids[1:3]; cache,cache_capacity=16)
            snapshot = flint_workspace_bits(a)
            saved = [(Array(s.key), Array(s.value), s.first_position) for s in cache.layers]
            broken = copy(params)
            delete!(broken,"lm_head.weight")
            @test_throws KeyError hf_flint_forward(model,broken,[17]; cache,cache_capacity=16)
            @test cache.tokens == 3
            @test [(Array(s.key), Array(s.value), s.first_position) for s in cache.layers] == saved
            b = hf_flint_forward(model,params,[7]; cache,cache_capacity=16)
            fresh = FlintKVCache(model)
            hf_flint_forward(model,params,ids[1:3]; cache=fresh,cache_capacity=16)
            ref = hf_flint_forward(model,params,[7]; cache=fresh,cache_capacity=16)
            @test flint_workspace_bits(b) == flint_workspace_bits(ref)
            @test flint_workspace_bits(a) == snapshot
            requests = (ids, reverse(ids))
            expected = [flint_workspace_bits.(run_tokens(tokens,FlintKVCache(model))) for tokens in requests]
            caches = [FlintKVCache(model) for _ in requests]
            tasks = [@async run_tokens(tokens, state) for (tokens,state) in zip(requests,caches)]
            for (job, state, result) in zip(tasks, caches, expected)
                @test flint_workspace_bits.(fetch(job)) == result
                @test state.tokens == length(ids)
            end
            @test cache.tokens == 4
            @test all(pointer(l.key) != pointer(r.key) for (l,r) in zip(caches[1].layers,caches[2].layers))
        finally
            for w in values(params)
                w isa AbstractNativeNVFP4Weight && close(w)
            end
        end
    end
end

@testset "Flint private token embedding and fused residual updates" begin
    rng = Xoshiro(2026121216)
    for T in (Float32, BFloat16), width in (1,257,2048)
        host = T.(randn(rng,Float32,19,width))
        table = CUDA.CuArray(host)
        for ids in ([1], [19], [1,3,19])
            output = LifeAI._flint_embed(table,ids)
            @test size(output) == (width,length(ids))
            @test flint_workspace_bits(output) == flint_workspace_bits(permutedims(Float32.(host[ids,:])))
            fill!(output,NaN32)
            @test Array(table) == host
        end
        @test_throws BoundsError LifeAI._flint_embed(table,[0])
        @test_throws BoundsError LifeAI._flint_embed(table,[20])
    end
    ext = Base.get_extension(LifeAI, :LifeAICUDAExt)
    x = CUDA.zeros(Float32,2048,1)
    ws = ext._FlintDecodeWorkspace(ntuple(_ -> similar(x),3), similar(x), CUDA.zeros(Float32,1,1,1,1))
    for i in 1:16
        a = randn(rng,Float32,2048,1) .* exp2(Float32(i-8))
        b = i % 4 == 0 ? -a : randn(rng,Float32,2048,1)
        w = CUDA.CuArray(BFloat16.(randn(rng,Float32,2048)))
        expected = CUDA.cu(a) .+ CUDA.cu(b)
        expected_norm = LifeAI._flint_norm(expected,w,1f-6)
        for alias in (true,false)
            copyto!(x,a)
            branch = alias ? ws.output : similar(x)
            copyto!(branch,b)
            updated, normed = LifeAI._flint_residual_norm!(ws,x,branch,w,1f-6)
            @test flint_workspace_bits(updated) == flint_workspace_bits(expected)
            @test flint_workspace_bits(normed) == flint_workspace_bits(expected_norm)
            if ext._flint_norm_warps(x,1) > 0
                @test updated === x
                @test normed === ws.output
            end
            if !alias
                @test Array(branch) == b
            end
        end
    end
    @test_throws DimensionMismatch LifeAI._flint_residual_norm!(ws,x,ws.output,
        CUDA.CuArray(ones(BFloat16,2047)),1f-6)
end

# Disable the workspace only for the reference pass, using the same prepared
# tensors, CUDA kernels, router and model geometry as the optimized pass.
struct _FlintUnbufferedParameters
    tensors::Dict{String,Any}
end
Base.getindex(p::_FlintUnbufferedParameters, name) = p.tensors[name]
LifeAI._flint_decode_workspace(model, p::_FlintUnbufferedParameters,
    x::CUDA.CuMatrix{Float32}, position) = nothing

@testset "Flint 2048-wide residual stream matches unbuffered decode" begin
    rng = Xoshiro(2026121217)
    model = FlintConfig(hidden_size=2048, head_dim=128, num_attention_heads=4, num_key_value_heads=4,
        num_hidden_layers=2, layer_types=["full_attention","sliding_attention"], sliding_window=3,
        intermediate_size=64, max_position_embeddings=32, vocab_size=32, bos_token_id=0,
        eos_token_id=[1], pad_token_id=2)
    params = Dict{String,Any}()
    shapes = flint_expected_tensor_shapes(model)
    try
        for name in sort!(collect(keys(shapes)))
            shape = shapes[name]
            if LifeAI._flint_quantizable(name)
                input = randn(rng,Float32,shape) ./ sqrt(Float32(shape[2]))
                params[name] = prepare_nvfp4_gemm(quantize_nvfp4(CUDA.cu(input));activation_scaling=:token)
            elseif endswith(name, "softmax_offset")
                params[name] = CUDA.cu(randn(rng,Float32,shape))
            else
                params[name] = CUDA.CuArray(BFloat16.(randn(rng,Float32,shape)))
            end
        end
        reference = _FlintUnbufferedParameters(params)
        function trace_request(tensors, tokens; retry=false)
            state = FlintKVCache(model)
            held = Any[]
            history = Any[]
            for (i,id) in enumerate(tokens)
                if retry && i == 5
                    broken = copy(params)
                    delete!(broken, "lm_head.weight")
                    @test_throws KeyError hf_flint_forward(model, broken, [31]; cache=state)
                    @test state.tokens == i - 1
                end
                push!(held, hf_flint_forward(model, tensors, [id]; cache=state))
                push!(history, [(flint_workspace_bits(l.key), flint_workspace_bits(l.value),
                    l.first_position, l.end_slot) for l in state.layers])
            end
            return flint_workspace_bits.(held), history
        end
        requests = ([1,5,9,13,17,21,25,29], [32,28,24,20,16,12,8,4])
        expected = [trace_request(reference, tokens) for tokens in requests]
        @test trace_request(params, first(requests);retry=true) == first(expected)
        tasks = [@async trace_request(params, tokens) for tokens in requests]
        @test fetch.(tasks) == expected
    finally
        for w in values(params)
            w isa AbstractNativeNVFP4Weight && close(w)
        end
    end
end

@testset "Flint single-token gate and merge reuse" begin
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    rng = Xoshiro(2026121218)
    for (experts,hidden) in ((4,8), (13,36), (256,2048))
        model = FlintConfig(num_hidden_layers=1, hidden_size=hidden, num_experts=experts,
            num_experts_per_tok=min(6,experts), mlp_only_layers=Int[])
        x = CUDA.cu(randn(rng,Float32,hidden,1))
        ws = ext._FlintDecodeWorkspace(ntuple(_ -> similar(x),3), similar(x), CUDA.zeros(Float32,1,1,1,1))
        gate = LifeAI._flint_gate_workspace(model,ws)
        @test Array(gate.coefficients) == [1f0,0f0]
        @test size(gate.logits) == (experts,1)
        @test pointer(gate.branch) != pointer(ws.output)
        addresses = map(pointer, (gate.coefficients, gate.logits, gate.branch))
        weight = CUDA.cu(randn(rng,Float32,experts,hidden))
        for scale in (0f0,1f0,-1f0,1f-5,1f3)
            input = x .* scale
            expected = weight * input
            fill!(gate.logits, NaN32)
            actual = LifeAI._flint_gate_logits(gate,weight,input)
            @test actual === gate.logits
            @test flint_workspace_bits(actual) == flint_workspace_bits(expected)
            @test flint_topk_routing(actual,model.num_experts_per_tok) ==
                flint_topk_routing(expected,model.num_experts_per_tok)
        end
        @test map(pointer,(gate.coefficients,gate.logits,gate.branch)) == addresses
        @test_throws DimensionMismatch LifeAI._flint_gate_logits(gate,weight,CUDA.zeros(Float32,hidden,2))
        @test_throws DimensionMismatch LifeAI._flint_gate_logits(gate,CUDA.zeros(Float32,experts+1,hidden),x)
        fill!(weight,NaN32)
        @test_throws ArgumentError flint_topk_routing(LifeAI._flint_gate_logits(gate,weight,x),1)
    end
    fixture = joinpath(@__DIR__,"flint","fixtures","tiny")
    native = prepare_flint_nvfp4(load_hf_flint_quantized(fixture;scheme=:nvfp4,device=CUDA.cu))
    model, params = native.model, native.parameters
    try
        x = CUDA.cu(randn(rng,Float32,model.hidden_size,1))
        ws = LifeAI._flint_decode_workspace(model,params,x,0)
        gate = LifeAI._flint_gate_workspace(model,ws)
        for i in 1:6
            input = CUDA.cu(randn(rng,Float32,model.hidden_size,1))
            old = Array(input)
            expected = LifeAI._flint_feedforward(model,params,"model.layers.2.mlp.",input,3)
            expected_bits = copy(flint_workspace_bits(expected))
            fill!(gate.branch,NaN32)
            actual = LifeAI._flint_feedforward(model,params,"model.layers.2.mlp.",input,3;gate)
            @test actual === gate.branch
            @test flint_workspace_bits(actual) == expected_bits
            @test Array(input) == old
            fill!(gate.branch,NaN32)
            @test flint_workspace_bits(expected) == expected_bits
        end
    finally
        for weight in values(params)
            weight isa AbstractNativeNVFP4Weight && close(weight)
        end
    end
end
