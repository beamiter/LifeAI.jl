using Test, LifeAI, CUDA, JSON3, Random
using BFloat16s: BFloat16
isdefined(@__MODULE__, :_flint_modelopt_fixture) || include(joinpath(@__DIR__,"flint_modelopt_fixture.jl"))

CUDA.functional() && native_nvfp4_supported() || error("native NVFP4 required")
CUDA.allowscalar(false)

@testset "Flint float import tiles preserve row order and source bits" begin
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    rng = Xoshiro(2026121305)
    mktempdir() do root
        path = joinpath(root,"model.safetensors")
        for (T,tag) in ((BFloat16,"BF16"),(Float32,"F32"))
            input = T === Float32 ? randn(rng,Float32,137,67) :
                copy(reinterpret(BFloat16,rand(rng,UInt16,137,67)))
            _write_flint_modelopt_shard(path,Dict("data"=>(tag,size(input),input)))
            reader = open_safetensors_reader(root)
            location = LifeAI._reader_location(reader,"data")
            for result_type in (BFloat16,Float32), rows in (1,7,32,65,137)
                expected = open(path) do io
                    LifeAI._read_flint_nvfp4_tensor(io,path,reader,"data",result_type)
                end
                actual = open(path) do io
                    ext._flint_stream_float_matrix(io,path,location,"data",result_type,rows*4*67)
                end
                @test size(actual) == (137,67)
                @test eltype(actual) == result_type
                @test reinterpret(UInt8,vec(Array(actual))) == reinterpret(UInt8,vec(expected))
            end
            open(path,"r+") do io
                truncate(io,filesize(path)-1)
            end
            @test_throws ArgumentError open(path) do io
                ext._flint_stream_float_matrix(io,path,location,"data",T,4096)
            end
        end
    end
end

@testset "Flint large packed imports respect separate shards, tails and padding" begin
    ext = Base.get_extension(LifeAI,:LifeAICUDAExt)
    rng = Xoshiro(2026121306)
    mktempdir() do root
        first_shard, second_shard = "one.safetensors","two.safetensors"
        path,scale_path = joinpath(root,first_shard),joinpath(root,second_shard)
        name = "lm_head.weight"
        names = Dict(name=>first_shard, name*"_scale"=>second_shard, name*"_scale_2"=>second_shard)
        write(joinpath(root,"model.safetensors.index.json"),JSON3.write((; weight_map=names)))
        scratch = ext._FlintImportBuffers()
        held = []
        for (m,k) in ((257,80),(384,64),(516,256),(19,16),(129,48))
            payload = rand(rng,UInt8,m,k÷2)
            blocks = rand(rng,0x00:0x7e,m,k÷16)
            scales = Dict{String,Any}(name*"_scale"=>("F8_E4M3",size(blocks),blocks),
                name*"_scale_2"=>("F32",(),Float32[0.125]))
            _write_flint_modelopt_shard(path,Dict(name=>("U8",size(payload),payload)))
            _write_flint_modelopt_shard(scale_path,scales)
            reader = open_safetensors_reader(root)
            load_chunked(limit,mode=:token) = open(path) do io
                ext._flint_stream_projection(io,path,reader,name,k,limit,mode,true,scratch)
            end
            w = NVFP4Weight(CUDA.cu(payload),CUDA.cu(blocks),0.125f0,k)
            for mode in (:global,:token)
                reference = prepare_nvfp4_gemm(w; activation_scaling=mode)
                try
                    for limit in (1,256*k÷2,2^20)
                        actual = load_chunked(limit,mode)
                        try
                            @test Array(actual.packed) == Array(reference.packed)
                            @test Array(actual.scales) == Array(reference.scales)
                            restored = nvfp4_weight(actual)
                            @test restored.packed == payload
                            @test restored.block_scales == blocks
                            @test restored.global_scale === 0.125f0
                            x = CUDA.cu(randn(rng,Float32,k,2))
                            @test Array(native_nvfp4_gemm(actual,x)) == Array(native_nvfp4_gemm(reference,x))
                        finally
                            close(actual)
                        end
                    end
                finally
                    close(reference)
                end
            end
            push!(held,(load_chunked(1),payload,copy(blocks)))
            # Poison every staging region, including unused tail bytes.
            for buffer in (scratch.raw,scratch.scales,scratch.swizzled,scratch.padded)
                fill!(buffer,0xff)
            end
            blocks[end,end] = 0xff
            _write_flint_modelopt_shard(scale_path,scales)
            @test_throws ArgumentError load_chunked(1)
            blocks[end,end] = 0x38
            scales[name*"_scale_2"][3][1] = NaN32
            _write_flint_modelopt_shard(scale_path,scales)
            @test_throws ArgumentError load_chunked(1)
        end
        for (w,payload,blocks) in held
            try
                restored = nvfp4_weight(w)
                @test restored.packed == payload
                @test restored.block_scales == blocks
            finally
                close(w)
            end
        end
    end
end

@testset "Flint public loader can force bounded staging" begin
    mktempdir() do root
        meta,shapes,tensors = _flint_modelopt_fixture()
        write(joinpath(root,"config.json"),JSON3.write(meta))
        _write_flint_modelopt_shard(joinpath(root,"model.safetensors"),tensors)
        @test_throws ArgumentError load_hf_flint_native_nvfp4(root;staging_bytes=0)
        @test_throws ArgumentError load_hf_flint_native_nvfp4(root;staging_bytes=true)
        for dtype in (BFloat16,Float32)
            direct = load_hf_flint_native_nvfp4(root;dtype)
            bounded = load_hf_flint_native_nvfp4(root;dtype,staging_bytes=1)
            try
                for name in keys(shapes)
                    a,b = direct.parameters[name], bounded.parameters[name]
                    if a isa AbstractNativeNVFP4Weight
                        @test Array(a.packed) == Array(b.packed)
                        @test Array(a.scales) == Array(b.scales)
                        @test nvfp4_weight(a).global_scale === nvfp4_weight(b).global_scale
                    else
                        @test Array(a) == Array(b)
                    end
                end
                for ids in ([1],[1,2,5])
                    a = hf_flint_forward(direct.model,direct.parameters,ids)
                    b = hf_flint_forward(bounded.model,bounded.parameters,ids)
                    @test Array(a) == Array(b)
                end
            finally
                for bundle in (direct,bounded),w in values(bundle.parameters)
                    w isa AbstractNativeNVFP4Weight && close(w)
                end
            end
        end
    end
end
