# Native FP4 storage is losslessly invertible. The shape and global scale
# are the only per-projection metadata needed alongside the prepared bytes.
struct _NativeFP4Shape
    rows::Int
    in_dim::Int
    global_scale::Float32
end
_NativeFP4Shape(w::LifeAI.NVFP4Weight) = _NativeFP4Shape(size(w,1), size(w,2), w.global_scale)

Base.size(s::_NativeFP4Shape) = (s.rows, s.in_dim)
Base.size(s::_NativeFP4Shape, d::Integer) = d == 1 ? s.rows : d == 2 ? s.in_dim :
    d > 2 ? 1 : throw(ArgumentError("dimension must be positive"))

# Metadata queries on the hot path must never call the export routine.
const _CompactNVFP4Weight = CUDANVFP4Weight{_NativeFP4Shape}
Base.size(w::_CompactNVFP4Weight) = size(w.weight)
Base.size(w::_CompactNVFP4Weight, d::Integer) = size(w.weight, d)
LifeAI.quantized_parameter_bytes(w::_CompactNVFP4Weight) =
    9 * size(w,1) * cld(size(w,2),16) + sizeof(Float32)

function LifeAI.nvfp4_weight(w::_CompactNVFP4Weight)
    CUDA.context() == w.context || throw(ArgumentError("native FP4 weight belongs to another CUDA context"))
    rows, input = size(w)
    blocks = cld(input,16)
    # Retain every original byte in the last logical 16-value block,
    # including the unused nibbles of odd-width weight matrices.
    packed = permutedims(view(Array(w.packed), 1:8blocks, 1:rows))
    swizzled = Array(w.scales)
    scales = Matrix{UInt8}(undef, rows, blocks)
    width = cld(blocks,4)*4
    @inbounds for block in 0:blocks-1, row in 0:rows-1
        scales[row+1,block+1] = swizzled[_native_fp4_scale_offset(row,block,width)]
    end
    return LifeAI.NVFP4Weight(packed, scales, w.weight.global_scale, input)
end

function LifeAI.load_hf_flint_native_nvfp4(path::AbstractString; dtype::Type=BFloat16,
        activation_scaling::Symbol=:token, grouped_decode::Bool=true,
        device_routing::Bool=false, staging_bytes::Integer=_FLINT_IMPORT_CHUNK_BYTES, on_progress=nothing)
    limit = LifeAI._strict_host_int(staging_bytes,"Flint import staging bytes")
    limit > 0 || throw(ArgumentError("Flint import staging bytes must be positive"))
    activation_scaling in (:global,:token) ||
        throw(ArgumentError("activation_scaling must be :global or :token"))
    device_routing && !grouped_decode && throw(ArgumentError("Flint device routing requires grouped decode"))
    LifeAI.native_nvfp4_supported() || throw(ArgumentError("native NVFP4 requires Blackwell and cuBLASLt >=12.8"))
    context = CUDA.context()
    scratch = _FlintImportBuffers()
    function read_weight(io, shard, reader, name, input, device)
        CUDA.context() == context || throw(ArgumentError("CUDA context changed during Flint import"))
        return _flint_stream_projection(io,shard,reader,name,input,limit,
            activation_scaling,grouped_decode,scratch)
    end
    function read_float(io, shard, reader, name, target_dtype, device)
        CUDA.context() == context || throw(ArgumentError("CUDA context changed during Flint import"))
        location = LifeAI._reader_location(reader,name)
        if length(location.shape) == 2 && location.data_stop-location.data_start > limit
            return _flint_stream_float_matrix(io,shard,location,name,target_dtype,limit)
        end
        return LifeAI._flint_read_float(io,shard,reader,name,target_dtype,device)
    end
    raw = LifeAI._load_hf_flint_nvfp4(path, read_weight; dtype, device=CUDA.cu, on_progress, read_float)
    CUDA.context() == context || throw(ArgumentError("CUDA context changed during Flint import"))
    CUDA.synchronize()
    native = merge(raw, (nvfp4_backend=:native, nvfp4_activation_scaling=activation_scaling,
        nvfp4_portable_device=:reconstruct))
    return device_routing ? LifeAI.prepare_flint_device_routing(native) : native
end
