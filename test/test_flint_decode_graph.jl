using CUDA, LifeAI, Random, Test
using BFloat16s: BFloat16
isdefined(@__MODULE__, :flint_route_fixture!) || include(joinpath(@__DIR__,"flint_route_fixture.jl"))

CUDA.functional() && native_nvfp4_supported() || error("Flint graph tests require Blackwell")
CUDA.allowscalar(false)

flint_graph_bits(x) = reinterpret(UInt32,vec(Array(x)))

function flint_graph_sequence(bundle,prefix,ids; retry=false)
    model,p = bundle.model,bundle.parameters
    cache = FlintKVCache(model)
    capacity = length(prefix)+length(ids)
    hf_flint_forward(model,p,prefix;cache,cache_capacity=capacity,output_logits=false)
    ref = FlintKVCache(model)
    hf_flint_forward(model,p,prefix;cache=ref,cache_capacity=capacity,output_logits=false)
    session = LifeAI._flint_decode_graph(model,p,cache,capacity)
    @test session.executable === nothing
    @test_throws ArgumentError LifeAI._flint_graph_step!(session,0)
    @test_throws ArgumentError LifeAI._flint_graph_step!(session,model.vocab_size+1)
    @test_throws ArgumentError LifeAI._flint_graph_step!(session,true)
    held = []
    for (index,id) in enumerate(ids)
        if retry && index == 3
            gate = p["model.layers.2.mlp.gate.weight"]
            backup = copy(gate)
            fill!(gate,NaN32)
            @test_throws ArgumentError LifeAI._flint_graph_step!(session,id)
            @test session.position == ref.tokens
            copyto!(gate,backup)
        end
        reference = hf_flint_forward(model,p,[id];cache=ref,cache_capacity=capacity)
        ordinary = p["model.layers.0.self_attn.q_proj.weight"]
        shared = p["model.layers.1.mlp.shared_expert.gate_proj.weight"]
        before = (native_nvfp4_stats(ordinary).native_calls,native_nvfp4_stats(shared).grouped_calls)
        actual = LifeAI._flint_graph_step!(session,id)
        @test (native_nvfp4_stats(ordinary).native_calls,native_nvfp4_stats(shared).grouped_calls) ==
            (before[1]+1,before[2]+1)
        @test session.position == ref.tokens
        @test session.executable !== nothing
        @test flint_graph_bits(actual) == flint_graph_bits(reference)
        push!(held,flint_graph_bits(actual))
        for (kv,r) in zip(session.data.history,ref.layers)
            start = kv.window == 0 ? 1 : mod(r.first_position,kv.window) + 1
            slots = start:start+size(r.key,3)-1
            @test flint_graph_bits(view(kv.key,:,:,slots)) == flint_graph_bits(r.key)
            @test flint_graph_bits(view(kv.value,:,:,slots)) == flint_graph_bits(r.value)
        end
    end
    @test cache.tokens == length(prefix)
    @test_throws ArgumentError LifeAI._flint_graph_step!(session,1)
    return held
end

@testset "Flint CUDA graph replays live token, position, routing and KV" begin
    if CUDA.capability(CUDA.device()) == v"12.0" && CUDA.compiler_version() >= v"12.8"
        m = FlintConfig(hidden_size=2048, head_dim=128, num_attention_heads=4, num_key_value_heads=4,
            num_hidden_layers=3, layer_types=["full_attention","sliding_attention","full_attention"],
            sliding_window=7, mlp_only_layers=[0], num_experts=256, num_experts_per_tok=6,
            moe_intermediate_size=512, shared_expert_intermediate_size=1024, decoder_sparse_step=1,
            intermediate_size=64, max_position_embeddings=1024, vocab_size=32, bos_token_id=0,
            eos_token_id=[1], pad_token_id=2)
        params = Dict{String,Any}()
        try
            rng = Xoshiro(2026121301)
            native = flint_route_fixture!(params,m)
            routed = prepare_flint_device_routing(native)
            events = Int[]
            @test_throws ArgumentError generate_flint_tokens(native,[3,5];max_new_tokens=2,cuda_graph=true,
                eos_ids=Int[],on_token=id -> push!(events,id),on_prefill=(i,n) -> push!(events,i))
            @test isempty(events)
            wrong_dtype = copy(params)
            wrong_dtype["model.norm.weight"] = CUDA.ones(Float32,2048)
            bad = prepare_flint_device_routing(merge(native,(parameters=wrong_dtype,)))
            @test_throws ArgumentError generate_flint_tokens(bad,[3,5];max_new_tokens=2,cuda_graph=true,
                eos_ids=Int[],on_token=id -> push!(events,id),on_prefill=(i,n) -> push!(events,i))
            @test isempty(events)
            prefix = [1,3,5]
            ids = rand(rng,1:32,14)
            flint_graph_sequence(routed,prefix,ids;retry=true)
            flint_graph_sequence(routed,rand(rng,1:32,126),ids[1:6])
            input = rand(rng,1:32,19)
            generate(graph;kw...) = generate_flint_tokens(routed,input;max_new_tokens=13,temperature=0,
                prefill_chunk_size=6,eos_ids=Int[],cuda_graph=graph,kw...)
            expected = generate(false)
            @test generate(true) == expected
            results = [@async generate(true) for _ in 1:2]
            @test fetch.(results) == [expected,expected]
            @test generate(true;on_token=id -> false) == expected[1:1]
            @test generate(true;on_prefill=(done,total) -> false) == Int[]
            calls = Ref(0)
            @test generate(true;on_token=id -> (calls[] += 1) < 4) == expected[1:4]
            @test calls[] == 4
            cache = FlintKVCache(m)
            hf_flint_forward(m,routed.parameters,prefix;cache)
            plan = LifeAI._flint_decode_graph(m,routed.parameters,cache,16)
            LifeAI._flint_graph_step!(plan,2)
            other = @async try
                LifeAI._flint_graph_step!(plan,3)
            catch err
                err
            end
            @test fetch(other) isa ArgumentError
            @test plan.position == 4
            close(params["model.layers.1.self_attn.o_proj.weight"])
            @test_throws ArgumentError LifeAI._flint_graph_step!(plan,4)
            @test plan.position == 4
        finally
            for w in values(params)
                w isa AbstractNativeNVFP4Weight && close(w)
            end
        end
    else
        @test_skip "SM120 required for CUDA graph expert dispatch"
    end
end

@testset "Flint graph attention uses only current splits and ring positions" begin
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    rng = Xoshiro(2026121302)
    d, heads, kvheads = 128,32,4
    q = CUDA.cu(randn(rng,Float32,d,heads,1))
    sinks = CUDA.cu(randn(rng,Float32,heads))
    k = CUDA.cu(randn(rng,Float32,d,kvheads,16411))
    v = CUDA.cu(randn(rng,Float32,d,kvheads,16411))
    partials = CUDA.CuArray{Float32}(undef,d+2,heads,1,128)
    output = similar(q)
    for (position,window) in ((0,0),(127,0),(128,0),(16383,0),(16384,0),(16410,0),
            (511,513),(512,513),(513,513),(1025,513),(4071,513),(232421,513))
        total = position+1
        width = window == 0 ? total : min(total,window)
        start = window > 0 && total > window ? total % window + 1 : 1
        slots = start:start+width-1
        expected = ext._flint_attention_splitk(q,view(k,:,:,slots),view(v,:,:,slots),sinks,
            total-width,position,window)
        fill!(partials,NaN32)
        inputs = CUDA.CuArray(Int32[1,position])
        CUDA.@cuda threads=256 blocks=(heads,1,128) shmem=(2d+67)*4 ext._flint_graph_partials_kernel!(
            partials,q,k,v,inputs,Int32(window),inv(sqrt(Float32(d))))
        CUDA.@cuda threads=256 blocks=heads shmem=129*4 ext._flint_graph_merge_kernel!(
            output,partials,sinks,inputs,Int32(window))
        @test flint_graph_bits(expected) == flint_graph_bits(output)
        fill!(partials,NaN32)
        CUDA.@cuda threads=512 blocks=(heads,1,128) ext._flint_graph_single_partials_kernel!(
            partials,q,k,v,inputs,Int32(window),inv(sqrt(Float32(d))))
        CUDA.@cuda threads=256 blocks=heads shmem=129*4 ext._flint_graph_merge_kernel!(
            output,partials,sinks,inputs,Int32(window))
        @test flint_graph_bits(expected) == flint_graph_bits(output)
    end
end
