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

function _flint_modelopt_fixture(; vocab_size=32, bos=0, eos=1)
    config = FlintConfig(vocab_size=vocab_size, hidden_size=16, intermediate_size=32,
        num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=1,
        head_dim=16, max_position_embeddings=32, sliding_window=4,
        mlp_only_layers=[0], moe_intermediate_size=16,
        shared_expert_intermediate_size=16, num_experts=2, num_experts_per_tok=1,
        bos_token_id=bos, eos_token_id=[eos], pad_token_id=eos)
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
    return metadata, shapes, tensors
end
