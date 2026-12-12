function _hf_flint_quantization_config(file)
    object = _hf_json(read(file, String), "Flint config.json")
    _hf_reject_duplicate_fields(object, "Flint config.json")
    get(object, "model_type", nothing) == "flint" || return nothing
    quantization = get(object, "quantization_config", nothing)
    quantization isa JSON3.Object || return nothing
    _hf_reject_duplicate_fields(quantization, "Flint quantization_config")
    return quantization
end

"""Recognize Flint's ModelOpt checkpoint metadata. The importer checks the concrete NVFP4 format."""
function is_hf_flint_nvfp4(path::AbstractString)
    file = joinpath(path, "config.json")
    isfile(file) || return false
    quantization = _hf_flint_quantization_config(file)
    return quantization !== nothing && get(quantization, "quant_method", nothing) == "modelopt"
end

function _check_flint_nvfp4_tensor(reader, name, shape, dtypes)
    location = _reader_location(reader, name)
    Tuple(location.shape) == shape || throw(DimensionMismatch(
        "Flint NVFP4 tensor `$name` has shape $(Tuple(location.shape)), expected $shape",
    ))
    location.dtype in dtypes || throw(ArgumentError(
        "Flint NVFP4 tensor `$name` has dtype $(location.dtype), expected $(join(dtypes, " or "))",
    ))
    return nothing
end

function _verify_flint_nvfp4_checkpoint(reader, shapes)
    expected_count = length(shapes)
    for (name, shape) in shapes
        if _flint_quantizable(name)
            output, input = shape
            input % NVFP4_BLOCK_SIZE == 0 || throw(DimensionMismatch(
                "Flint NVFP4 tensor `$name` input dimension must be divisible by $NVFP4_BLOCK_SIZE",
            ))
            _check_flint_nvfp4_tensor(reader, name, (output, input ÷ 2), ("U8",))
            _check_flint_nvfp4_tensor(reader, name * "_scale", (output, input ÷ NVFP4_BLOCK_SIZE), ("F8_E4M3",))
            _check_flint_nvfp4_tensor(reader, name * "_scale_2", (), ("F32",))
            expected_count += 2
        else
            _check_flint_nvfp4_tensor(reader, name, shape, ("BF16", "F32"))
        end
    end
    length(reader.locations) == expected_count || throw(ArgumentError(
        "Flint NVFP4 checkpoint contains unexpected tensors",
    ))
    return nothing
end

function _read_flint_nvfp4_tensor(io, shard, reader, name, target_dtype)
    location = _reader_location(reader, name)
    raw = if location.path == shard
        _read_safetensors_storage(io, location, name)
    else
        _read_safetensors_storage(location, name)
    end
    target_dtype === UInt8 && return _semantic_array(raw, location.shape)
    return _decode_safetensors_values(raw, location.dtype, location.shape; target_dtype)
end

function _read_flint_nvfp4_weight(io, shard, reader, name, input, device)
    packed = _read_flint_nvfp4_tensor(io, shard, reader, name, UInt8)
    block_scales = _read_flint_nvfp4_tensor(io, shard, reader, name * "_scale", UInt8)
    global_scale = only(_read_flint_nvfp4_tensor(io, shard, reader, name * "_scale_2", Float32))
    # ModelOpt stores low-nibble-first E2M1 and multiplicative E4M3/F32 scales.
    return NVFP4Weight(device(packed), device(block_scales), global_scale, input)
end

"""
    load_hf_flint_nvfp4(path; dtype=Float32, device=identity, on_progress=nothing)

Load the released Flint ModelOpt W4A16 NVFP4 safetensors checkpoint directly.
Projections retain their exact E2M1 weights and E4M3/F32 scales. The `dtype`
sets storage for floating-point tensors, with routing and attention sink
tensors loaded as Float32. `device` receives each unpacked float tensor or
packed byte matrix. `on_progress`, when supplied, receives a tensor name,
its one-based index and the total number of model tensors.
"""
function load_hf_flint_nvfp4(path::AbstractString; dtype::Type=Float32, device=identity, on_progress=nothing)
    return _load_hf_flint_nvfp4(path, _read_flint_nvfp4_weight; dtype, device, on_progress)
end

"""
    load_hf_flint_native_nvfp4(path; dtype=BFloat16, activation_scaling=:token,
        grouped_decode=true, device_routing=false, staging_bytes=8*1024*1024, on_progress=nothing)

Load a ModelOpt Flint checkpoint directly into native CUDA FP4 layouts.
Each projection is validated and copied once, without retaining a second
portable payload on CPU or GPU. `nvfp4_weight` and `save_flint_quantized`
restore the original bytes one projection at a time. Requires CUDA and a
native NVFP4 device. Gate and attention sink tensors always use Float32.
For large matrices `staging_bytes` sets the target size of one payload
buffer. Float tensors need at least one complete row. Packed projections
use 128-row groups aligned to the native block-scale layout.
"""
load_hf_flint_native_nvfp4(path; kwargs...) =
    throw(ArgumentError("native Flint loading requires an AbstractString path and the LifeAI CUDA extension"))

function _flint_read_float(io, shard, reader, name, target_dtype, device)
    return device(_read_flint_nvfp4_tensor(io, shard, reader, name, target_dtype))
end

function _load_hf_flint_nvfp4(path, read_weight; dtype, device, on_progress, read_float=_flint_read_float)
    dtype in (Float32, BFloat16) || throw(ArgumentError("Flint dtype must be Float32 or BFloat16"))
    model = load_hf_flint_config(path)
    metadata = _hf_flint_quantization_config(joinpath(path, "config.json"))
    metadata !== nothing && get(metadata, "quant_method", nothing) == "modelopt" &&
        get(metadata, "quant_algo", nothing) == "W4A16_NVFP4" ||
        throw(ArgumentError("expected Flint ModelOpt W4A16_NVFP4 checkpoint metadata"))
    block_size = _hf_strict_host_int(get(metadata, "group_size", nothing), "Flint NVFP4 group_size")
    block_size == NVFP4_BLOCK_SIZE || throw(ArgumentError("Flint NVFP4 group_size must be $NVFP4_BLOCK_SIZE"))
    get(metadata, "kv_cache_quant_algo", nothing) === nothing &&
        get(metadata, "kv_cache_scheme", nothing) === nothing ||
        throw(ArgumentError("Flint NVFP4 requires an unquantized KV cache"))
    reader = open_safetensors_reader(path)
    shapes = flint_expected_tensor_shapes(model)
    _verify_flint_nvfp4_checkpoint(reader, shapes)
    names_by_shard = Dict{String,Vector{String}}()
    for name in keys(shapes)
        push!(get!(Vector{String}, names_by_shard, reader.locations[name].path), name)
    end
    parameters = Dict{String,Any}()
    index = 0
    total = length(shapes)
    for shard in sort!(collect(keys(names_by_shard)))
        names = sort!(names_by_shard[shard]; by=name -> reader.locations[name].data_start)
        open(shard, "r") do io
            for name in names
                parameters[name] = if _flint_quantizable(name)
                    read_weight(io, shard, reader, name, shapes[name][2], device)
                else
                    target_dtype = endswith(name, ".mlp.gate.weight") || endswith(name, ".softmax_offset") ? Float32 : dtype
                    read_float(io, shard, reader, name, target_dtype, device)
                end
                index += 1
                on_progress === nothing || on_progress(name, index, total)
            end
        end
    end
    return (;
        model, parameters, source=abspath(path),
        quantization=(scheme=:nvfp4, group=NVFP4_BLOCK_SIZE, calibration=:checkpoint),
    )
end
