using Test, LifeAI, CUDA, Random

CUDA.functional() || error("Flint fused CUDA kernel tests require a functional GPU")
CUDA.allowscalar(false)
const _FlintDecodeKernelExt = Base.get_extension(LifeAI,:LifeAICUDAExt)

@testset "Fused Flint expert activation and NVFP4 packing" begin
    # This kernel has no Blackwell-specific instructions. Check its bytes on
    # ordinary CUDA devices too, including partial blocks and a second thread pass.
    rng = Xoshiro(2026121201)
    widths = (1, 37, 512, 1024, 4129)
    padded = map(n -> cld(n, 32) * 32, widths)
    weights = Tuple(rand(rng, Float32, length(widths)))
    gate_up = ntuple(2length(widths)) do i
        width = widths[cld(i, 2)]
        values = randn(rng, Float32, cld(width,4)*4, 1)
        values[width+1:end] .= NaN32
        CUDA.cu(values)
    end
    fill!(gate_up[1], 0f0)
    activated = ntuple(length(widths)) do i
        gate, up = gate_up[2i-1], gate_up[2i]
        ((gate ./ (1f0 .+ exp.(-gate))) .* up)[1:widths[i], :]
    end
    packed = map(k -> CUDA.zeros(UInt8, k ÷ 2, 1), padded)
    scales = map(k -> CUDA.zeros(UInt8, 512 * cld(k, 64)), padded)
    scalars = map(_ -> CUDA.zeros(Float32, 4), widths)
    CUDA.@cuda threads=256 blocks=length(widths) _FlintDecodeKernelExt._flint_expert_pack_kernel!(
        packed, scales, scalars, gate_up, widths, weights)
    for i in eachindex(widths)
        expected = quantize_nvfp4(permutedims(Array(activated[i])))
        device = LifeAI._flint_weight_to_device(CUDA.cu, expected)
        payload, blocks = _FlintDecodeKernelExt._native_fp4_repack(device, 1, padded[i])
        @test Array(packed[i]) == Array(payload)
        @test Array(scales[i]) == Array(blocks)
        @test Array(scalars[i]) == Float32[expected.global_scale * weights[i], 0, expected.global_scale, 0]
    end
end

function flint_kernel_norm_reference(input, weight, epsilon)
    return input .* inv.(sqrt.(sum(abs2,input;dims=1)./size(input,1) .+ Float32(epsilon))) .*
        reshape(weight,:,ntuple(_->1,ndims(input)-1)...)
end

function flint_kernel_rope_reference(input, positions, theta)
    d=size(input,1);half=d÷2
    frequencies=Float32(theta) .^ (-Float32.(0:half-1) .* (2f0/d))
    angles=reshape(frequencies,half,1) .* reshape(Float32.(positions),1,:)
    cosine,sine=reshape(cos.(angles),half,1,:),reshape(sin.(angles),half,1,:)
    a,b=input[1:half,:,:],input[half+1:end,:,:]
    return cat(a.*cosine.-b.*sine,b.*cosine.+a.*sine;dims=1)
end

@testset "Fused Flint RMSNorm across token and head dimensions" begin
    rng=Xoshiro(20261028031)
    for shape in ((1,1),(17,3),(128,32,1),(128,4,16),(2048,1),(4096,1),(2048,16))
        input=randn(rng,Float32,shape)
        weight=randn(rng,Float32,shape[1])
        expected=flint_kernel_norm_reference(input,weight,1f-5)
        device,scale=CUDA.cu(input),CUDA.cu(weight)
        actual=Array(LifeAI._flint_norm(device,scale,1f-5))
        old=Array(invoke(LifeAI._flint_norm,Tuple{Any,Any,Any},device,scale,1f-5))
        @test size(actual)==shape
        @test actual≈expected atol=3f-6 rtol=3f-6
        @test actual≈old atol=3f-6 rtol=3f-6
        @test Array(device)==input
        @test Array(scale)==weight
    end
    @test all(iszero,Array(LifeAI._flint_norm(CUDA.zeros(Float32,2048,1),CUDA.ones(Float32,2048),1f-5)))
    @test_throws DimensionMismatch LifeAI._flint_norm(CUDA.zeros(Float32,17,1),CUDA.ones(Float32,16),1f-5)
    @test size(LifeAI._flint_norm(CUDA.zeros(Float32,17,0),CUDA.ones(Float32,17),1f-5))==(17,0)
end

@testset "Flint BF16 norm uses the CUDA reduction order" begin
    rng = Xoshiro(2026121211)
    for shape in ((128,4,1), (128,32,1), (2048,1), (128,8,1), (128,4,17),
                  (128,32,4096), (2048,2), (2048,128), (2048,512), (2051,1), (32,), (17,3))
        weights = LifeAI.BFloat16.(randn(rng, Float32, first(shape)))
        device_weights = CUDA.CuArray(weights)
        for i in 1:(prod(shape) > 65536 ? 1 : 8)
            x = randn(rng, Float32, shape)
            if i == 2
                fill!(x, -0f0)
            elseif i == 3
                x .*= 1f-18
            elseif i == 4
                x[1:37:end] .*= 1000f0
            elseif i == 5
                x .*= 1f15
            end
            input = CUDA.CuArray(x)
            epsilon = isodd(i) ? 1f-6 : 1f-5
            expected = invoke(LifeAI._flint_norm, Tuple{Any,Any,Any}, input, device_weights, epsilon)
            actual = LifeAI._flint_norm(input, device_weights, epsilon)
            @test size(actual) == shape
            @test reinterpret(UInt32, Array(actual)) == reinterpret(UInt32, Array(expected))
            @test isequal(Array(input), x)
        end
        @test Array(device_weights) == weights
    end
    scale = CUDA.CuArray(ones(LifeAI.BFloat16,2048))
    @test size(LifeAI._flint_norm(CUDA.zeros(Float32,2048,0), scale, 1f-5)) == (2048,0)
    @test_throws DimensionMismatch LifeAI._flint_norm(CUDA.zeros(Float32,128,4,1), scale, 1f-5)
    @test_throws ArgumentError LifeAI._flint_norm(CUDA.zeros(Float32,0,1),
        CUDA.CuArray(LifeAI.BFloat16[]), 1f-5)
    sources = [CUDA.cu(randn(rng,Float32,2048,1)) for _ in 1:6]
    expected = [Array(invoke(LifeAI._flint_norm, Tuple{Any,Any,Any}, x, scale, 1f-6))
        for x in sources]
    tasks = [@async LifeAI._flint_norm(x, scale, 1f-6) for x in sources]
    @test all(isequal(Array(fetch(job)), ref) for (job,ref) in zip(tasks,expected))
    @test length(_FlintDecodeKernelExt._flint_decode_kernel_context().norm_warps) <= 3
end

# Simulate CUDA.jl's adjacent-lane shuffle on the host, including neutral
# lanes in a final partial block. Use powers of two to pad each reduction.
function flint_norm_tree(values)
    sums = zeros(Float32, nextpow(2, length(values)))
    copyto!(sums, 1, values, 1, length(values))
    while length(sums) > 1
        sums = sums[1:2:end] .+ sums[2:2:end]
    end
    return only(sums)
end

@testset "Flint BF16 norm block geometries" begin
    ext = _FlintDecodeKernelExt
    cache = ext._flint_decode_kernel_context().norm_warps
    # Require actual dispatch for the head shapes if the device can reduce
    # all 128 rows in one CUDA block. The hidden shape can use a fallback.
    for heads in (4,32)
        shape = (128, heads, 1)
        plan = ext._qwen3_build_abs2_plan(CUDA.zeros(Float32,1,heads,1), CUDA.zeros(Float32,shape))
        @test cache[heads] == (plan.mode === :single && plan.threads == 128 ? 4 : 0)
    end
    x = randn(Xoshiro(2026121212), Float32, 2048, 1)
    input = CUDA.CuArray(x)
    weight = CUDA.CuArray(ones(LifeAI.BFloat16,2048))
    plan = ext._qwen3_build_abs2_plan(CUDA.zeros(Float32,1,1), input)
    if plan.mode === :partial && 256 <= plan.threads <= 1024 &&
            plan.threads % 32 == 0 && plan.blocks == cld(2048, plan.threads)
        @test cache[1] == plan.threads ÷ 32
    end
    # Exercise the fused kernel itself even when the device selected a
    # fallback. Different block widths imply different Float32 addition trees.
    for warps in (8, 13, 16, 20, 24, 32)
        partials = [flint_norm_tree(abs2.(x[start:min(end,start+32warps-1)]))
            for start in 1:32warps:length(x)]
        total = flint_norm_tree(partials)
        expected = x .* inv(sqrt(total / 2048f0 + 1f-6))
        output = similar(input)
        CUDA.@cuda threads=256 blocks=1 _FlintDecodeKernelExt._flint_bf16_norm_kernel!(
            output, input, weight, 1f-6, warps, Val(2048))
        @test reinterpret(UInt32, Array(output)) == reinterpret(UInt32, expected)
    end
end

@testset "Flint BF16 query and key normalization with rotary windows" begin
    rng = Xoshiro(2026121214)
    for (d, heads, tokens, start) in ((128,4,1,2047), (128,32,1,262143), (128,4,2,2047),
            (128,32,129,1999), (128,4,1024,8192), (128,32,1024,1537),
            (128,4,4096,4096), (128,32,4096,1023), (128,8,9,42), (64,4,2,2047))
        x = randn(rng, Float32, d, heads, tokens)
        w = LifeAI.BFloat16.(randn(rng, Float32, d))
        input, weight = CUDA.CuArray(x), CUDA.CuArray(w)
        for positions in (nothing, start:start+tokens-1)
            expected = LifeAI._flint_norm(input, weight, 1f-6)
            positions === nothing || (expected = LifeAI._flint_rope(expected, positions, 1000000.0))
            out = LifeAI._flint_prepare_heads(input, weight, 1f-6, positions, 1000000.0)
            @test size(out) == size(x)
            @test reinterpret(UInt32, Array(out)) == reinterpret(UInt32, Array(expected))
        end
        @test Array(input) == x
        @test Array(weight) == w
    end
    x = CUDA.cu(randn(rng, Float32, 128, 4, 4))
    weight = CUDA.CuArray(ones(LifeAI.BFloat16,128))
    @test_throws DimensionMismatch LifeAI._flint_prepare_heads(x,
        CUDA.CuArray(ones(LifeAI.BFloat16,127)), 1f-5, 0:3, 10000)
    starts = [2048i-2 for i in 1:10]
    tasks = [@async LifeAI._flint_prepare_heads(x, weight, 1f-5, p:p+3, 10000) for p in starts]
    for (task,p) in zip(tasks,starts)
        ref = LifeAI._flint_rope(LifeAI._flint_norm(x, weight, 1f-5), p:p+3, 10000)
        @test reinterpret(UInt32, Array(fetch(task))) == reinterpret(UInt32, Array(ref))
    end
    @test length(_FlintDecodeKernelExt._flint_decode_kernel_context().rope_tables) <= 8
end

@testset "Cached fused Flint RoPE matches CPU trigonometric windows" begin
    rng=Xoshiro(20261028032)
    for (shape,position) in (((4,4,1),0),((128,32,1),1),((128,4,1),2047),
            ((128,32,1),2048),((128,32,1),8191),((128,4,1),262143),
            ((256,8,1),8000),((128,32,16),64),((128,4,16),2040))
        input=randn(rng,Float32,shape)
        positions=position:position+shape[3]-1
        expected=flint_kernel_rope_reference(input,positions,1000000f0)
        device=CUDA.cu(input)
        actual=Array(LifeAI._flint_rope(device,positions,1000000f0))
        old=Array(invoke(LifeAI._flint_rope,Tuple{Any,Any,Any},device,positions,1000000f0))
        @test size(actual)==shape
        @test actual≈expected atol=1f-6 rtol=1f-6
        @test actual==old
        @test Array(device)==input
    end
    # Exercise eviction after more windows than the bounded per-context cache.
    input=CUDA.cu(randn(rng,Float32,128,4,1))
    for window in 0:10
        positions=(window*2048):(window*2048)
        actual=LifeAI._flint_rope(input,positions,1000000f0)
        @test Array(actual)≈flint_kernel_rope_reference(Array(input),positions,1000000f0) atol=1f-6 rtol=1f-6
    end
    context=_FlintDecodeKernelExt._flint_decode_kernel_context()
    @test length(context.rope_tables)<=8
    @test length(context.rope_order)==length(context.rope_tables)
    tasks=[@async begin
        positions=(i*2048):(i*2048)
        Array(LifeAI._flint_rope(input,positions,1000000f0))
    end for i in 0:9]
    for (i,task) in enumerate(tasks)
        positions=((i-1)*2048):((i-1)*2048)
        @test fetch(task)≈flint_kernel_rope_reference(Array(input),positions,1000000f0) atol=1f-6 rtol=1f-6
    end
end

@testset "Flint GPU greedy sampling preserves finite checks and Julia ties" begin
    rng=Xoshiro(20261028033)
    for count in (1,17,1024,150144,1000000)
        input=randn(rng,Float32,count)
        expected=LifeAI._sample_token(input,Xoshiro(1);temperature=0)
        actual=LifeAI._flint_sample_token(CUDA.cu(reshape(input,:,1)),Xoshiro(1);temperature=0)
        @test actual==expected
    end
    for input in (Float32[-0.0,0.0],Float32[0.0,-0.0],zeros(Float32,1025),
            Float32[1,3,3,2],Float32[-3,-2,-2,-5])
        @test LifeAI._flint_sample_token(CUDA.cu(reshape(input,:,1)),rng;temperature=0)==argmax(input)
    end
    for value in (Inf32,-Inf32,NaN32), where_index in (1,256,150144)
        input=zeros(Float32,150144,1);input[where_index]=value
        @test_throws ArgumentError LifeAI._flint_sample_token(CUDA.cu(input),rng;temperature=0)
    end
    device=CUDA.zeros(Float32,17,1)
    for temperature in (true,false,-1f0,NaN32,Inf32)
        @test_throws ArgumentError LifeAI._flint_sample_token(device,rng;temperature)
    end
    @test_throws ArgumentError LifeAI._flint_sample_token(CUDA.zeros(Float32,0,1),rng;temperature=0)
    @test_throws ArgumentError LifeAI._flint_sample_token(CUDA.zeros(Float32,1000001,1),rng;temperature=0)
    host=Float32[0.4,2.1,-1.5,0.8]
    @test LifeAI._flint_sample_token(CUDA.cu(reshape(host,:,1)),Xoshiro(22);temperature=1,top_k=3,top_p=0.9)==
        LifeAI._sample_token(host,Xoshiro(22);temperature=1,top_k=3,top_p=0.9)
    @test LifeAI._flint_sample_token(CUDA.cu(reshape(host,:,1)),rng;temperature=1,top_k=3,top_p=0.9,sample_uniform=0.5)==
        LifeAI._sample_token(host,rng;temperature=1,top_k=3,top_p=0.9,sample_uniform=0.5)
    hosts=[randn(rng,Float32,150144) for _ in 1:8]
    tasks=[@async LifeAI._flint_sample_token(CUDA.cu(reshape(host,:,1)),Xoshiro(0);temperature=0) for host in hosts]
    @test fetch.(tasks)==argmax.(hosts)
end
