using Test
using Random
using LifeAI
using JSON3

@testset "Flint and Ripple portable BF16 storage tags" begin
    mktempdir() do directory
        values = LifeAI.BFloat16[1.25 -0.0; 0.0 -3.5]
        record = LifeAI._flint_write_array(directory, "bf16.bin", values)
        @test record["dtype"] == "BFloat16"
        for tag in ("BFloat16", "Core.BFloat16")
            record["dtype"] = tag
            restored = LifeAI._flint_read_array(directory, record, size(values))
            @test eltype(restored) === LifeAI.BFloat16
            @test reinterpret(UInt16, restored) == reinterpret(UInt16, values)
            @test_throws ArgumentError LifeAI._flint_read_array(directory, record, size(values); dtype=Float32)
        end
        record["dtype"] = "Other.BFloat16"
        @test_throws ArgumentError LifeAI._flint_read_array(directory, record, size(values))
    end
end

@testset "Flint weight-only quantization and portable artifacts" begin
    c = FlintConfig(vocab_size=32, hidden_size=8, intermediate_size=12,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=4, max_position_embeddings=32, sliding_window=3,
        mlp_only_layers=[0], moe_intermediate_size=4,
        shared_expert_intermediate_size=8, num_experts=3, num_experts_per_tok=2,
        bos_token_id=0, eos_token_id=[1], pad_token_id=1)
    rng = Xoshiro(107)
    parameters = Dict{String,Any}(name => randn(rng, Float32, shape) .* 0.1f0
        for (name, shape) in flint_expected_tensor_shapes(c))
    quant8 = quantize_flint_parameters(parameters; scheme=:int8)
    quant4 = quantize_flint_parameters(parameters; scheme=:int4, group=4)
    for name in keys(parameters)
        if LifeAI._flint_quantizable(name)
            @test quant8[name] isa Int8ChannelWeight
            @test quant4[name] isa Int4GroupWeight
            reconstructed8 = Float32.(LifeAI._dequantize_bf16(quant8[name]))
            @test maximum(abs.(reconstructed8 .- parameters[name])) < 0.003f0
        else
            @test quant8[name] == parameters[name]
            @test quant4[name] == parameters[name]
            @test quant4[name] !== parameters[name]
        end
    end
    @test quantized_parameter_bytes(quant4) < quantized_parameter_bytes(parameters)
    @test quantized_parameter_bytes(quant8) < quantized_parameter_bytes(parameters)
    @test_throws ArgumentError quantize_flint_parameters(parameters; group=3)
    @test_throws ArgumentError quantize_flint_parameters(parameters; calibration=:activation_mse)
    @test_throws ArgumentError quantize_flint_parameters(parameters; scheme=:float8)
    @test_throws ArgumentError quantize_flint_parameters(parameters; group=16)
    invalid = copy(parameters)
    invalid["model.norm.weight"] = fill(Float32(NaN), c.hidden_size)
    @test_throws ArgumentError quantize_flint_parameters(invalid)

    for quantized in (quant4, quant8, parameters)
        mktempdir() do directory
            destination = joinpath(directory, "artifact")
            @test save_flint_quantized(destination, (model=c, parameters=quantized)) == destination
            restored = load_flint_quantized(destination)
            @test LifeAI.flint_config_dict(restored.model) == LifeAI.flint_config_dict(c)
            @test quantized_parameter_bytes(restored.parameters) == quantized_parameter_bytes(quantized)
            for name in keys(quantized)
                left, right = quantized[name], restored.parameters[name]
                if left isa Int4GroupWeight
                    @test left.packed == right.packed
                    @test left.scale == right.scale
                    @test left.group == right.group
                elseif left isa Int8ChannelWeight
                    @test left.q == right.q
                    @test left.scale == right.scale
                else
                    @test left == right
                end
            end
            @test_throws ArgumentError save_flint_quantized(destination, (model=c, parameters=quantized))
            manifest = LifeAI.JSON3.read(read(joinpath(destination, "manifest.json"), String))
            payload = joinpath(destination, String(manifest["tensors"][1]["values"]["file"]))
            open(payload, "r+") do io
                first_byte = read(io, UInt8)
                seekstart(io)
                write(io, first_byte ⊻ 0x01)
            end
            @test_throws ArgumentError load_flint_quantized(destination)
        end
    end
end

function _write_flint_modelopt_shard(path, tensors)
    header = Dict{String,Any}()
    payload = IOBuffer()
    for (name, (dtype, dimensions, values)) in tensors
        start = position(payload)
        data = length(dimensions) == 2 ? vec(permutedims(values)) : vec(values)
        write(payload, data)
        header[name] = (; dtype, shape=collect(dimensions), data_offsets=[start, position(payload)])
    end
    encoded = JSON3.write(header)
    open(path, "w") do io
        write(io, htol(UInt64(ncodeunits(encoded))), encoded, take!(payload))
    end
end

@testset "Flint ModelOpt NVFP4 checkpoint import" begin
    config = FlintConfig(vocab_size=32, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, max_position_embeddings=32, sliding_window=4,
        mlp_only_layers=[0], moe_intermediate_size=16,
        shared_expert_intermediate_size=16, num_experts=2, num_experts_per_tok=1,
        bos_token_id=0, eos_token_id=[1], pad_token_id=1)
    metadata = LifeAI.flint_config_dict(config)
    metadata["quantization_config"] = Dict("quant_method" => "modelopt",
        "quant_algo" => "W4A16_NVFP4", "group_size" => 16)
    shapes = flint_expected_tensor_shapes(config)
    tensors = Dict{String,Any}()
    for (name, dimensions) in shapes
        if LifeAI._flint_quantizable(name)
            rows, width = dimensions
            stem = chopsuffix(name, ".weight")
            packed = [isodd(row + col) ? 0x21 : 0xc3 for row in 1:rows, col in 1:width÷2]
            blocks = [isodd(row + col) ? 0x40 : 0x38 for row in 1:rows, col in 1:width÷16]
            tensors[name] = ("U8", size(packed), packed)
            tensors[stem * ".weight_scale"] = ("F8_E4M3", size(blocks), blocks)
            tensors[stem * ".weight_scale_2"] = ("F32", (), Float32[0.25])
        else
            tensors[name] = ("F32", dimensions, ones(Float32, dimensions))
        end
    end
    mktempdir() do directory
        config_path = joinpath(directory, "config.json")
        shard_path = joinpath(directory, "model.safetensors")
        write(config_path, JSON3.write(metadata))
        _write_flint_modelopt_shard(shard_path, tensors)
        @test is_hf_flint_nvfp4(directory)
        progress = String[]
        imported = load_hf_flint_nvfp4(directory; on_progress=(name, _, _) -> push!(progress, name))
        @test Set(progress) == Set(keys(shapes)) == Set(keys(imported.parameters))
        @test length(progress) == length(shapes)
        @test imported.quantization == (scheme=:nvfp4, group=16, calibration=:checkpoint)
        name = "model.layers.1.mlp.experts.0.gate_proj.weight"
        weight = imported.parameters[name]
        @test weight.packed == tensors[name][3]
        @test weight.block_scales == tensors[chopsuffix(name, ".weight") * ".weight_scale"][3]
        @test weight.global_scale === 0.25f0
        @test dequantize_nvfp4(weight)[1:2, 1:4] == Float32[0.375 -0.5 0.125 0.25; 0.25 0.5 0.75 -1]
        @test load_hf_flint_quantized(directory; scheme=:nvfp4).parameters[name].packed == weight.packed
        @test_throws ArgumentError load_hf_flint_quantized(directory; scheme=:int8)
        @test_throws ArgumentError load_hf_flint_model(directory)

        scale_name = chopsuffix(name, ".weight") * ".weight_scale_2"
        original = tensors[scale_name]
        tensors[scale_name] = ("F32", (), Float32[Inf])
        _write_flint_modelopt_shard(shard_path, tensors)
        @test_throws ArgumentError load_hf_flint_nvfp4(directory)
        tensors[scale_name] = original
        _write_flint_modelopt_shard(shard_path, tensors)

        metadata["quantization_config"]["quant_algo"] = "NVFP4"
        write(config_path, JSON3.write(metadata))
        @test_throws ArgumentError load_hf_flint_nvfp4(directory)
    end
end
