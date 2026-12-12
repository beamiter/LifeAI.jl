module FlintCLIProtocolTests
using Test, LifeAI, JSON3
include(joinpath(@__DIR__,"..","scripts","run_flint.jl"))
include(joinpath(@__DIR__,"flint_tokenizer_fixture.jl"))
include(joinpath(@__DIR__,"flint_modelopt_fixture.jl"))

function run_for_json(args)
    return mktemp() do path, io
        redirect_stdout(io) do
            main(args)
        end
        flush(io)
        seekstart(io)
        JSON3.read(read(io))
    end
end

@testset "Flint CLI validates native options before inference" begin
    for options in (["--routing","invalid"],["--grouped-decode","invalid"],
            ["--cuda-graph","invalid"],["--float-dtype","invalid"],["--portable-device","invalid"],
            ["--cuda-graph","on"],["--routing","device"],["--portable-device","reconstruct"],
            ["--device","cuda","--routing","device","--grouped-decode","off"],
            ["--device","cuda","--routing","device","--nvfp4-backend","reference"])
        @test_throws ErrorException main(["missing";options])
    end
end

@testset "Flint CLI round-trips both storage precisions" begin
    mktempdir() do root
        metadata,_,tensors = _flint_modelopt_fixture(;vocab_size=260,bos=256,eos=257)
        write(joinpath(root,"config.json"),JSON3.write(metadata))
        _write_flint_modelopt_shard(joinpath(root,"model.safetensors"),tensors)
        _write_flint_test_tokenizer(root)
        for (dtype,tag) in (("bf16","BFloat16"),("f32","Float32"))
            dir = joinpath(root,dtype)
            args = ["--raw","--prompt","go","--temperature","0","--max-new-tokens","3",
                "--nvfp4-backend","reference","--float-dtype",dtype]
            initial = run_for_json([root;args;"--save-quantized";dir])
            restored = run_for_json([dir;args])
            @test initial.token_ids == restored.token_ids
            @test initial.text == restored.text
            @test initial.generated_tokens == restored.generated_tokens == 3
            @test initial.routing == restored.routing == "host"
            @test initial.portable_device == restored.portable_device == "none"
            @test !initial.cuda_graph && !restored.cuda_graph
            @test initial.embedding_dtype == restored.embedding_dtype == tag
            @test initial.native_fp4_calls == initial.grouped_fp4_calls == 0
            @test initial.host_portable_weight_bytes == initial.gpu_weight_bytes == 0
            @test initial.parameter_bytes == restored.parameter_bytes > 0
        end
        @test_throws ErrorException main([joinpath(root,"f32"),"--float-dtype","bf16"])
    end
end
end
