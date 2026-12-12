using Test, LifeAI, CUDA, JSON3, Random
using BFloat16s: BFloat16
isdefined(@__MODULE__, :_flint_modelopt_fixture) || include(joinpath(@__DIR__,"flint_modelopt_fixture.jl"))

CUDA.functional() && native_nvfp4_supported() || error("compact FP4 tests require native CUDA NVFP4")
CUDA.allowscalar(false)

function check_compact_projection(host, prepared)
    stats = native_nvfp4_stats(prepared)
    @test stats.portable_device === :reconstruct
    @test stats.portable_weight_bytes == 0
    @test stats.prepared_weight_bytes == stats.gpu_weight_bytes
    @test quantized_parameter_bytes(prepared) == quantized_parameter_bytes(host)
    @test size(prepared) == size(host)
    @test size(prepared,3) == 1
    @test_throws ArgumentError size(prepared,0)
    restored = nvfp4_weight(prepared)
    @test restored.packed isa Matrix{UInt8} && restored.block_scales isa Matrix{UInt8}
    @test restored.packed == host.packed
    @test restored.block_scales == host.block_scales
    @test restored.global_scale === host.global_scale
    @test restored.in_dim == host.in_dim
    # The next export reads the unchanged device data again.
    fill!(restored.packed,0xff)
    fill!(restored.block_scales,0x00)
    @test nvfp4_weight(prepared).packed == host.packed
    @test nvfp4_weight(prepared).block_scales == host.block_scales
end

@testset "Compact NVFP4 preserves all encoded bytes and logical dimensions" begin
    rng = Xoshiro(2026121223)
    for (m,k) in ((1,1),(3,16),(17,19),(129,65),(131,2047),(512,2048),(2048,512),(2048,1024))
        # Include arbitrary unused nibbles, signed zero and all legal scale encodings.
        blocks = cld(k,16)
        host = NVFP4Weight(rand(rng,UInt8,m,8blocks), rand(rng,0x00:0x7e,m,blocks), 0.125f0,k)
        source = LifeAI._flint_weight_to_device(CUDA.cu,host)
        baseline = prepare_nvfp4_gemm(source)
        compact = prepare_nvfp4_gemm(source; portable_device=:reconstruct)
        try
            check_compact_projection(host,compact)
            @test Array(compact.packed) == Array(baseline.packed)
            @test Array(compact.scales) == Array(baseline.scales)
            for n in (1,3)
                x = CUDA.cu(randn(rng,Float32,k,n))
                @test Array(native_nvfp4_gemm(compact,x)) == Array(native_nvfp4_gemm(baseline,x))
            end
        finally
            close(compact)
            close(baseline)
        end
    end
end

@testset "Direct native ModelOpt import and portable export" begin
    mktempdir() do directory
        metadata, shapes, tensors = _flint_modelopt_fixture()
        write(joinpath(directory,"config.json"),JSON3.write(metadata))
        shard = joinpath(directory,"model.safetensors")
        _write_flint_modelopt_shard(shard,tensors)
        @test_throws ArgumentError load_hf_flint_native_nvfp4(directory; dtype=Float64)
        @test_throws ArgumentError load_hf_flint_native_nvfp4(directory; activation_scaling=:bad)
        @test_throws ArgumentError load_hf_flint_native_nvfp4(directory; grouped_decode=false,device_routing=true)
        for (dtype,scaling) in ((Float32,:global),(BFloat16,:token))
            progress = Tuple{String,Int,Int}[]
            raw = load_hf_flint_nvfp4(directory;dtype,device=CUDA.cu)
            baseline = prepare_flint_nvfp4(raw;activation_scaling=scaling)
            direct = load_hf_flint_native_nvfp4(directory;dtype,activation_scaling=scaling,
                on_progress=(name,i,total) -> push!(progress,(name,i,total)))
            try
                @test Set(first.(progress)) == Set(keys(shapes))
                @test getindex.(progress,2) == collect(1:length(shapes))
                @test all(p -> last(p) == length(shapes),progress)
                @test direct.nvfp4_activation_scaling === scaling
                @test direct.quantization == baseline.quantization
                @test quantized_parameter_bytes(direct.parameters) == quantized_parameter_bytes(raw.parameters)
                memory = flint_native_fp4_stats(direct)
                @test memory.host_portable_weight_bytes == 0
                @test memory.gpu_weight_bytes == memory.prepared_weight_bytes
                @test memory.gpu_weight_bytes < flint_native_fp4_stats(baseline).gpu_weight_bytes
                for (name,w) in direct.parameters
                    original = raw.parameters[name]
                    reference = baseline.parameters[name]
                    if w isa AbstractNativeNVFP4Weight
                        host = NVFP4Weight(Array(original.packed),Array(original.block_scales),
                            original.global_scale, original.in_dim)
                        check_compact_projection(host,w)
                        @test Array(w.packed) == Array(reference.packed)
                        @test Array(w.scales) == Array(reference.scales)
                    else
                        @test eltype(w) === eltype(reference)
                        @test Array(w) == Array(reference)
                    end
                end
                output = joinpath(directory,"artifact-"*String(scaling))
                save_flint_quantized(output,direct)
                restored = load_flint_quantized(output)
                for (name,w) in restored.parameters
                    original = raw.parameters[name]
                    if w isa NVFP4Weight
                        @test w.packed == Array(original.packed)
                        @test w.block_scales == Array(original.block_scales)
                        @test w.global_scale === original.global_scale
                    else
                        @test Array(original) == w
                    end
                end
                for ids in ([1,3,5,7],[9])
                    a = hf_flint_forward(baseline.model,baseline.parameters,ids)
                    b = hf_flint_forward(direct.model,direct.parameters,ids)
                    @test reinterpret(UInt32,vec(Array(a))) == reinterpret(UInt32,vec(Array(b)))
                end
            finally
                for bundle in (direct,baseline), w in values(bundle.parameters)
                    w isa AbstractNativeNVFP4Weight && close(w)
                end
            end
        end
        name = "model.layers.1.mlp.experts.0.gate_proj.weight"
        tensors[name*"_scale"][3][end] = 0x7f
        _write_flint_modelopt_shard(shard,tensors)
        @test_throws ArgumentError load_hf_flint_native_nvfp4(directory)
        tensors[name*"_scale"][3][end] = 0x38
        tensors[name*"_scale_2"][3][1] = Inf32
        _write_flint_modelopt_shard(shard,tensors)
        @test_throws ArgumentError load_hf_flint_native_nvfp4(directory)
    end
end
