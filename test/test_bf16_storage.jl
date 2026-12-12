using LifeAI, Test, Random
using BFloat16s: BFloat16

# Independent scalar oracle. Do not let LLVM widen the reference conversion.
Base.@noinline bf16_storage_reference(x::Float32) = BFloat16(x)

@testset "BF16 storage matches scalar rounding and preserves encoded values" begin
    # Every high word, either side of the rounding boundary, signed zeros,
    # denormals, infinities and NaNs with and without a retained payload.
    words = UInt32[(h << 16) | UInt32(lo) for h in UInt32(0):UInt32(65535)
        for lo in (0x0000,0x0001,0x7fff,0x8000,0x8001,0xffff)]
    append!(words, rand(Xoshiro(2026121303),UInt32,65536))
    x = copy(reshape(reinterpret(Float32,words),256,:))
    ref = bf16_storage_reference.(x)
    for values in (x, vec(x), view(x,2:2:256,:), transpose(x), adjoint(x), PermutedDimsArray(x,(2,1)))
        result = LifeAI._bf16_storage(values)
        @test size(result) == size(values)
        @test eltype(result) == BFloat16
        @test reinterpret(UInt16,vec(result)) == reinterpret(UInt16,vec(bf16_storage_reference.(values)))
    end
    @test reinterpret(UInt16,vec(LifeAI._host_storage_bf16.(x))) == reinterpret(UInt16,vec(ref))
    @test reinterpret(UInt16,vec(LifeAI._bf16_storage(ref))) == reinterpret(UInt16,vec(ref))
    @test LifeAI._bf16_storage(x) !== x
    encoded = collect(reinterpret(UInt8,vec(x)))
    decoded = LifeAI._decode_safetensors_values(encoded,"F32",[size(x,2),size(x,1)];target_dtype=BFloat16)
    @test reinterpret(UInt16,vec(decoded)) == reinterpret(UInt16,vec(permutedims(ref)))
    destination = similar(decoded)
    LifeAI._decode_safetensors_values!(destination,encoded,"F32",collect(size(decoded)))
    @test reinterpret(UInt16,vec(destination)) == reinterpret(UInt16,vec(decoded))

    rng = Xoshiro(2026121304)
    matrix = randn(rng,Float32,37,128)
    name = "model.layers.0.self_attn.q_proj.weight"
    layers = Dict{String,Any}(name=>matrix)
    for scheme in (:bf16,:int4,:int8)
        weight = quantize_flint_parameters(layers;scheme)[name]
        host = scheme === :bf16 ? matrix : LifeAI._flint_dequantize(weight)
        @test LifeAI._dequantize_bf16(weight) == bf16_storage_reference.(host)
    end
end

@testset "BF16 RoPE tables respect requested prefixes before transfer" begin
    rope = LifeAI.RoPE(128; max_seq_len=513)
    for count in (1,63,257,513)
        seen = Tuple{Int,Int}[]
        destination(x) = (push!(seen,size(x)); x)
        c,s = LifeAI._bf16_rope_tables(rope,count; to_device=destination)
        @test seen == [(64,count),(64,count)]
        @test c == bf16_storage_reference.(rope.cos_cache[:,1:count])
        @test s == bf16_storage_reference.(rope.sin_cache[:,1:count])
    end
    @test LifeAI._bf16_rope_tables(rope) == LifeAI._bf16_rope_tables(rope,513)
    @test_throws BoundsError LifeAI._bf16_rope_tables(rope,514)
    mask = LifeAI._bf16a_causal_mask(64,256)
    @test eltype(mask) == BFloat16
    @test all(iszero,mask[:,1:193])
    @test mask[1,194] == BFloat16(LifeAI._BF16_MASK_MIN)
    @test iszero(mask[64,256])
end
