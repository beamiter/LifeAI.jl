module Chapter186Weights

using Test, JSON3
using SHA: sha256
import LifeAI

digest(bytes) = bytes2hex(sha256(bytes))

@testset "Pinned SD 1.5 snapshot" begin
    spec = LifeAI._SD15_MANIFEST
    @test spec.model_id == "stable-diffusion-v1-5/stable-diffusion-v1-5"
    @test spec.revision == "451f4fe16113bff5a5d2269ed5ad43b0592e9a14"
    @test length(unique(f.path for f in spec.files)) == length(spec.files) == 15
    @test sum(f -> f.bytes, spec.files) == 2_742_217_630
    @test all(f -> occursin(r"^[a-z_]+(/[a-z_]+)?[.a-z0-9_]+$", f.path), spec.files)
    @test all(f -> occursin(r"^[0-9a-f]{64}$", f.sha256), spec.files)
    @test count(f -> haskey(f, :header_sha256), spec.files) == 4
    for component in (:unet, :vae, :safety_checker, :text_encoder)
        _, part = LifeAI._sd15_component(".", component)
        @test endswith(part.path, ".fp16.safetensors")
        @test occursin(r"^[0-9a-f]{64}$", part.header_sha256)
    end
    mktempdir() do dir
        @test_throws ArgumentError LifeAI.inspect_sd15_weights(dir)
        @test_throws ArgumentError LifeAI.inspect_sd15_weights(dir; verify=false)
        @test_throws ArgumentError LifeAI.load_sd15_tensor(dir, :other, "no")
        @test_throws ArgumentError LifeAI.load_sd15_tensor(dir, :unet, "conv_in.weight")
        for n in (-1, 0, true, 1.2, big(2)^65)
            @test_throws ArgumentError LifeAI.download_sd15_weights(dir; chunk_bytes=n)
        end
        # Validate every preexisting file before attempting any network access.
        bad = joinpath(dir, "model_index.json")
        write(bad, zeros(UInt8, 541))
        @test_throws ArgumentError LifeAI.download_sd15_weights(dir)
        @test read(bad) == zeros(UInt8, 541)
        index = only(f for f in spec.files if f.path == "model_index.json")
        @test_throws ArgumentError LifeAI._sd15_check(bad, index, false)
        write(bad, "truncated")
        @test_throws ArgumentError LifeAI.download_sd15_weights(dir)
        @test read(bad, String) == "truncated"
        mkpath(joinpath(dir, ".cache", "huggingface"))
        @test LifeAI._sd15_root(dir) == abspath(dir)
        extra = joinpath(mkpath(joinpath(dir, "tokenizer")), "tokenizer.json")
        write(extra, "{}")
        @test_throws ArgumentError LifeAI._sd15_root(dir)
        rm(extra)
        if !Sys.iswindows()
            symlink(bad, joinpath(dir, "tokenizer", "vocab.json"))
            @test_throws ArgumentError LifeAI._sd15_root(dir)
        end
    end
end

function weight_fixture(file)
    index = Dict("projection" => (; dtype="F16", shape=[2, 3], data_offsets=[0, 12]),
                 "positions" => (; dtype="I64", shape=[1, 2], data_offsets=[12, 28]))
    json = JSON3.write(index)
    json *= " "^mod(-sizeof(json), 8)
    header = [reinterpret(UInt8, [htol(UInt64(sizeof(json)))]); codeunits(json)]
    open(file, "w") do io
        write(io, header)
        write(io, htol.(reinterpret(UInt16, Float16.(1:6))))
        write(io, htol.(Int64[0, 1]))
    end
    return (; path=basename(file), bytes=filesize(file), sha256=digest(read(file)),
            header_sha256=digest(header))
end

@testset "Selective F16 and I64 reads in PyTorch axis order" begin
    mktempdir() do dir
        path = joinpath(dir, "fixture.safetensors")
        spec = weight_fixture(path)
        LifeAI._sd15_check(path, spec, true)
        # Other checkpoint loaders retain their original supported dtypes.
        @test_throws ArgumentError LifeAI._safetensors_entries(path)
        entries, base = LifeAI._sd15_entries(path, spec)
        read_one(name) = LifeAI._sd15_read_tensor(path, entries, base, name)
        weight, positions = read_one("projection"), read_one("positions")
        @test weight == Float16[1 2 3; 4 5 6]
        @test eltype(weight) == Float16
        @test positions == Int64[0 1]
        @test eltype(positions) == Int64
        @test_throws ArgumentError read_one("absent")
        bytes = read(path)
        bytes[end] ⊻= 0x01
        write(path, bytes)
        @test_throws ArgumentError LifeAI._sd15_check(path, spec, true)
        LifeAI._sd15_check(path, spec, false)
        @test LifeAI._sd15_entries(path, spec) == (entries, base)
        bytes[10] ⊻= 0x01
        write(path, bytes)
        @test_throws ArgumentError LifeAI._sd15_entries(path, spec)
        write(path, zeros(UInt8, 8))
        @test_throws ArgumentError LifeAI._sd15_check(path, spec, false)
        @test_throws ArgumentError LifeAI._sd15_entries(path, spec)
    end
end

@testset "HTTP byte ranges and atomic publication" begin
    mktempdir() do dir
        bytes = collect(UInt8, 0:9)
        path = joinpath(dir, "test.bin")
        spec = (; path=basename(path), bytes=length(bytes), sha256=digest(bytes))
        urls = String[]
        ranges = String[]
        function fetch_range(url; headers, output)
            push!(urls, url)
            range = last(only(headers))
            push!(ranges, range)
            lo, hi = parse.(Int, split(chopprefix(range, "bytes="), '-'))
            write(output, bytes[lo+1:hi+1])
            return (; status=206, headers=["Content-Range" => "bytes $lo-$hi/10"])
        end
        LifeAI._sd15_fetch(fetch_range, path, spec, 4)
        @test ranges == ["bytes=0-3", "bytes=4-7", "bytes=8-9"]
        @test all(url -> endswith(url, "/resolve/$(LifeAI._SD15_MANIFEST.revision)/test.bin"), urls)
        @test read(path) == bytes
        rm(path)
        function whole(url; headers, output)
            write(output, bytes)
            return (; status=200)
        end
        wrong = merge(spec, (; sha256="0"^64))
        @test_throws ArgumentError LifeAI._sd15_fetch(whole, path, wrong, 4)
        @test isempty(readdir(dir))
        function shifted(url; headers, output)
            write(output, bytes[2:5])
            return (; status=206, headers=["Content-Range" => "bytes 1-4/10"])
        end
        @test_throws ArgumentError LifeAI._sd15_fetch(shifted, path, spec, 4)
        @test isempty(readdir(dir))
        LifeAI._sd15_fetch(whole, path, spec, 4)
        @test read(path) == bytes
    end
end

if !isempty(get(ENV, "LIFEAI_SD15_MODEL_DIR", ""))
    @testset "Real SD 1.5 tensors" begin
        dir = ENV["LIFEAI_SD15_MODEL_DIR"]
        result = LifeAI.inspect_sd15_weights(dir)
        @test result.verified
        @test result.dir == abspath(dir)
        @test result.bytes == 2_742_217_630
        @test result.components.unet.tensors == 686
        @test result.components.vae.tensors == 248
        @test result.components.text_encoder.tensors == 197
        @test result.components.safety_checker.tensors == 397
        @test sum(c -> c.int64, result.components) == 2
        @test !LifeAI.inspect_sd15_weights(dir; verify=false).verified
        weight = LifeAI.load_sd15_tensor(dir, :unet, "conv_in.weight"; verify=false)
        @test size(weight) == (320, 4, 3, 3)
        @test reinterpret(UInt16, weight[1, 1, 1, :]) == UInt16[0xa717, 0x2cc3, 0x2d90]
        ids = LifeAI.load_sd15_tensor(dir, :text_encoder,
            "text_model.embeddings.position_ids"; verify=false)
        @test ids == reshape(Int64.(0:76), 1, :)
        @test_throws ArgumentError LifeAI.load_sd15_tensor(dir, :vae, "absent"; verify=false)
    end
end
end
