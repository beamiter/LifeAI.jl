# Host bindings to the pinned TVM FFI, DLPack and CUDA Runtime C ABIs.
# The kernels use the stream supplied by the request executing the model.
module InklingNativeFP4

using Libdl: dlsym

export NativeFP4Libraries, NativeStream, NativeTensor, call_tvm!,
       nvfp4_grouped_gemm!, nvfp4_quantize!, nvfp4_swiglu_quantize!

struct DLDevice
    kind::Int32
    id::Int32
end

struct DLDataType
    code::UInt8
    bits::UInt8
    lanes::UInt16
end

struct DLTensor
    data::Ptr{Cvoid}
    device::DLDevice
    ndim::Int32
    dtype::DLDataType
    shape::Ptr{Int64}
    strides::Ptr{Int64}
    byte_offset::UInt64
end

struct TVMAny
    type_index::Int32
    zero_padding::UInt32
    payload::UInt64
end

const TVM_NONE = TVMAny(0, 0, 0)
const DLU8 = DLDataType(1, 8, 1)
const DLI32 = DLDataType(0, 32, 1)
const DLF32 = DLDataType(2, 32, 1)
const DLBF16 = DLDataType(4, 16, 1)

struct NativeStream
    device::DLDevice
    handle::Ptr{Cvoid}
end
NativeStream(device::Integer, handle::Ptr; device_type::Integer=2) =
    NativeStream(DLDevice(device_type, device), handle)

struct NativeTensor{A}
    owner::A
    dtype::DLDataType
    shape::Vector{Int64}
    strides::Vector{Int64}
end

function NativeTensor(owner::AbstractArray, dtype::DLDataType)
    8sizeof(eltype(owner)) == dtype.bits * dtype.lanes || throw(ArgumentError("DLPack dtype does not match storage width"))
    layout = strides_of_contiguous(size(owner))
    strides(owner) == layout || throw(ArgumentError("Inkling native tensor storage must be contiguous"))
    shape = Int64[reverse(size(owner))...]
    return NativeTensor(owner, dtype, shape, Int64[reverse(layout)...])
end

function strides_of_contiguous(shape::Tuple)
    return isempty(shape) ? () : ntuple(i -> prod(shape[1:i-1]; init=1), length(shape))
end

struct TVMApi
    handle::Ptr{Cvoid}
    set_stream::Ptr{Cvoid}
    take_error::Ptr{Cvoid}
    decref::Ptr{Cvoid}
end

struct TVMVersion
    major::UInt32
    minor::UInt32
    patch::UInt32
end

function native_tvm_api(handle::Ptr{Cvoid})
    version = Ref(TVMVersion(0, 0, 0))
    ccall(dlsym(handle, :TVMFFIGetVersion), Cvoid, (Ref{TVMVersion},), version)
    major, minor, patch = version[].major, version[].minor, version[].patch
    (major, minor, patch) == (0, 1, 11) ||
        throw(ArgumentError("Inkling native bundle needs TVM FFI 0.1.11, got $major.$minor.$patch"))
    return TVMApi(handle, dlsym(handle, :TVMFFIEnvSetStream),
        dlsym(handle, :TVMFFIErrorMoveFromRaised), dlsym(handle, :TVMFFIObjectDecRef))
end

struct NativeFP4Libraries
    api::TVMApi
    cudart::Ptr{Cvoid}
    gemm::Ptr{Cvoid}
    grouped::Ptr{Cvoid}
    quantizers::Dict{Int,Tuple{Ptr{Cvoid},Ptr{Cvoid},Ptr{Cvoid}}}
end

function NativeFP4Libraries(tvm::TVMApi, cudart::Ptr{Cvoid}, gemm::Ptr{Cvoid},
        quant1152::Ptr{Cvoid}, quant2304::Ptr{Cvoid})
    quantizers = Dict(width => (handle, dlsym(handle, :__tvm_ffi_nvfp4_quantize),
        dlsym(handle, :__tvm_ffi_nvfp4_swiglu_quantize))
        for (width, handle) in ((1152, quant1152), (2304, quant2304)))
    return NativeFP4Libraries(tvm, cudart, gemm,
        dlsym(gemm, :__tvm_ffi_group_gemm_nvfp4_nt_groupwise), quantizers)
end

struct TVMByteArray
    data::Ptr{UInt8}
    size::Csize_t
end

function _throw_tvm(api::TVMApi, status)
    error_handle = Ref{Ptr{Cvoid}}(C_NULL)
    ccall(api.take_error, Cvoid, (Ref{Ptr{Cvoid}},), error_handle)
    error_handle[] == C_NULL && error("TVM FFI status $status")
    try
        # TVMFFIErrorCell follows the 24-byte TVMFFIObject header.
        cell = Ptr{TVMByteArray}(error_handle[] + 24)
        kind = unsafe_load(cell, 1)
        message = unsafe_load(cell, 2)
        error("TVM FFI status $status ($(unsafe_string(kind.data, kind.size))): " *
            unsafe_string(message.data, message.size))
    finally
        ccall(api.decref, Cint, (Ptr{Cvoid},), error_handle[])
    end
end

@inline _pack(value::Bool) = TVMAny(2, 0, UInt64(value))
@inline _pack(value::Integer) = TVMAny(1, 0, reinterpret(UInt64, Int64(value)))
@inline _pack(value::AbstractFloat) = TVMAny(3, 0, reinterpret(UInt64, Float64(value)))
@inline _pack(ptr::Ptr{DLTensor}) = TVMAny(7, 0, UInt64(UInt(ptr)))

function _tensor_view(arg::NativeTensor, device::DLDevice)
    address = pointer(arg.owner)
    address isa Ptr && throw(ArgumentError("Inkling native kernels require CUDA tensor storage"))
    return DLTensor(Ptr{Cvoid}(UInt(address)), device, length(arg.shape),
        arg.dtype, pointer(arg.shape), pointer(arg.strides), 0)
end

# TVM consumes the DLTensor descriptors before returning from a host call.
# Keep the CUDA owners alive through completion of the submitted stream work.
function call_tvm!(api::TVMApi, stream::NativeStream, func::Ptr{Cvoid}, raw_args...)
    stream.device.kind == 2 || throw(ArgumentError("Inkling native kernels require a CUDA stream"))
    args = Vector{TVMAny}(undef, length(raw_args))
    tensors = Vector{DLTensor}(undef, count(x -> x isa NativeTensor, raw_args))
    result = Ref(TVM_NONE)
    saved = Ref{Ptr{Cvoid}}(C_NULL)
    kind, id = stream.device.kind, stream.device.id
    GC.@preserve raw_args args tensors result saved begin
        tensor_index = 0
        for (index, arg) in pairs(raw_args)
            if arg isa NativeTensor
                tensor_index += 1
                tensors[tensor_index] = _tensor_view(arg, stream.device)
                args[index] = _pack(pointer(tensors, tensor_index))
            else
                args[index] = _pack(arg)
            end
        end
        status = ccall(api.set_stream, Cint, (Cint, Cint, Ptr{Cvoid}, Ref{Ptr{Cvoid}}),
            kind, id, stream.handle, saved)
        iszero(status) || _throw_tvm(api, status)
        try
            status = ccall(func, Cint, (Ptr{Cvoid}, Ptr{TVMAny}, Cint, Ref{TVMAny}),
                C_NULL, args, length(args), result)
            iszero(status) || _throw_tvm(api, status)
        finally
            status = ccall(api.set_stream, Cint, (Cint, Cint, Ptr{Cvoid}, Ptr{Ptr{Cvoid}}),
                kind, id, saved[], C_NULL)
            iszero(status) || _throw_tvm(api, status)
        end
    end
    return result[]
end

call_tvm!(lib::NativeFP4Libraries, stream::NativeStream, func::Ptr{Cvoid}, args...) =
    call_tvm!(lib.api, stream, func, args...)

function nvfp4_quantize!(lib, stream, x, dst2src, values, scales, amax, offsets, top_k, sm_count)
    _, quantize, _ = lib.quantizers[size(x, 1)]
    call_tvm!(lib, stream, quantize, NativeTensor(x, DLBF16), NativeTensor(dst2src, DLI32),
        NativeTensor(values, DLU8), NativeTensor(scales, DLU8), NativeTensor(amax, DLF32),
        NativeTensor(offsets, DLI32), top_k, sm_count)
    return nothing
end

function nvfp4_swiglu_quantize!(lib, stream, acc, acc_amax, w_amax, w_denominator, gammas,
        values, scales, amax, offsets, gate_cap, up_cap, sm_count)
    _, _, swiglu_quantize = lib.quantizers[size(acc, 1) ÷ 2]
    call_tvm!(lib, stream, swiglu_quantize, NativeTensor(acc, DLBF16), NativeTensor(acc_amax, DLF32),
        NativeTensor(w_amax, DLF32), NativeTensor(w_denominator, DLF32), NativeTensor(gammas, DLF32),
        NativeTensor(values, DLU8), NativeTensor(scales, DLU8), NativeTensor(amax, DLF32),
        NativeTensor(offsets, DLI32), gate_cap, up_cap, sm_count)
    return nothing
end

function nvfp4_grouped_gemm!(lib, stream, workint, workfloat, values, weight,
        actscales, weightscales, out, alpha, offsets; tile_n=32, tile_k=256, swap_ab=true)
    n, k = size(weight, 2), 2size(weight, 1)
    call_tvm!(lib, stream, lib.grouped, NativeTensor(workint, DLU8), NativeTensor(workfloat, DLU8),
        NativeTensor(values, DLU8), NativeTensor(weight, DLU8), NativeTensor(actscales, DLU8),
        NativeTensor(weightscales, DLU8), NativeTensor(out, DLBF16), NativeTensor(alpha, DLF32),
        NativeTensor(offsets, DLI32), n, k, 128, tile_n, tile_k, swap_ab)
    return out
end

end

module InklingNativeMXFP8

using Libdl: dlsym
import ..InklingNativeFP4 as TVM

export NativeMXFP8Libraries, mxfp8_scale_rows, mxfp8_weight_scale_words,
       mxfp8_quantize!, mxfp8_swiglu_quantize!, mxfp8_grouped_gemm!

const DLF8E4M3FN = TVM.DLDataType(10, 8, 1)

struct TVMRawString
    value::String
end

@inline TVM._pack(arg::TVMRawString) = TVM.TVMAny(8, 0, UInt64(UInt(pointer(arg.value))))

struct NativeMXFP8Libraries
    runtime::TVM.NativeFP4Libraries
    gemm::Ptr{Cvoid}
    grouped::Ptr{Cvoid}
    tuned::Ptr{Cvoid}
    quantizers::Dict{Int,Tuple{Ptr{Cvoid},Ptr{Cvoid}}}
end

function NativeMXFP8Libraries(runtime::TVM.NativeFP4Libraries, gemm::Ptr{Cvoid})
    quantizers = Dict(width => (dlsym(owner, :__tvm_ffi_mxfp8_quantize),
        dlsym(owner, :__tvm_ffi_mxfp8_swiglu_quantize))
        for (width, (owner, _, _)) in runtime.quantizers)
    return NativeMXFP8Libraries(runtime, gemm, dlsym(gemm, :__tvm_ffi_moe_gemm_mxfp8_nt_groupwise),
        dlsym(gemm, :__tvm_ffi_moe_gemm_mxfp8_nt_groupwise_tuned), quantizers)
end

mxfp8_scale_rows(rows, experts) = 4 * ((rows + 3 * experts) ÷ 4)

function mxfp8_weight_scale_words(scales::AbstractArray{UInt8,3})
    size(scales, 1) % 4 == 0 || throw(DimensionMismatch("MXFP8 scale blocks must be divisible by four"))
    return permutedims(reinterpret(Int32, scales), (2, 1, 3))
end

function _activation_scale_tensor(a::AbstractMatrix{Int32})
    rows, words = size(a)
    return TVM.NativeTensor(a, TVM.DLI32, Int64[rows, words], Int64[1, rows])
end

function _expert_scale_tensor(b::AbstractArray{Int32,3})
    rows, words, experts = size(b)
    return TVM.NativeTensor(b, TVM.DLI32, Int64[experts, rows, words], Int64[rows * words, 1, rows])
end

# The caller zero-initializes the exponent owner before each quantization.
# The quantizer receives (K/128,m_padded), while the GEMM receives its transpose.
function mxfp8_quantize!(lib::NativeMXFP8Libraries, stream, x, dst2src, values,
        exponents, offsets, top_k, sm_count)
    m_padded = size(exponents, 1)
    quantize, _ = lib.quantizers[size(x, 1)]
    TVM.call_tvm!(lib.runtime, stream, quantize, TVM.NativeTensor(x, TVM.DLBF16),
        TVM.NativeTensor(dst2src, TVM.DLI32), TVM.NativeTensor(values, TVM.DLU8),
        TVM.NativeTensor(exponents, TVM.DLI32), TVM.NativeTensor(offsets, TVM.DLI32),
        top_k, m_padded, sm_count)
    return nothing
end

function mxfp8_swiglu_quantize!(lib::NativeMXFP8Libraries, stream, acc, gammas, values,
        exponents, offsets, gate_cap, up_cap, sm_count)
    m_padded = size(exponents, 1)
    _, swiglu = lib.quantizers[size(acc, 1) ÷ 2]
    TVM.call_tvm!(lib.runtime, stream, swiglu, TVM.NativeTensor(acc, TVM.DLBF16),
        TVM.NativeTensor(gammas, TVM.DLF32), TVM.NativeTensor(values, TVM.DLU8),
        TVM.NativeTensor(exponents, TVM.DLI32), TVM.NativeTensor(offsets, TVM.DLI32),
        m_padded, gate_cap, up_cap, sm_count)
    return nothing
end

function mxfp8_grouped_gemm!(lib::NativeMXFP8Libraries, stream, values, weight,
        exponents, word_scales, out, offsets; tactic=nothing)
    args = (TVM.NativeTensor(values, DLF8E4M3FN), TVM.NativeTensor(weight, DLF8E4M3FN),
        _activation_scale_tensor(exponents), _expert_scale_tensor(word_scales),
        TVM.NativeTensor(offsets, TVM.DLI32), TVM.NativeTensor(out, TVM.DLBF16),
        TVMRawString("MN"), 1, 1, 32, 0)
    if tactic === nothing
        TVM.call_tvm!(lib.runtime, stream, lib.grouped, args...)
    else
        TVM.call_tvm!(lib.runtime, stream, lib.tuned, args..., tactic...)
    end
    return out
end

end

module InklingNativeRoute

using Libdl: dlsym
using ..InklingNativeFP4: InklingNativeFP4, NativeFP4Libraries, NativeStream, NativeTensor, call_tvm!

export NativeRouteLibrary, route_metadata!

const F = InklingNativeFP4

struct NativeRouteLibrary
    api::F.TVMApi
    handle::Ptr{Cvoid}
    route::Ptr{Cvoid}
end

function NativeRouteLibrary(lib::NativeFP4Libraries, handle::Ptr{Cvoid})
    return NativeRouteLibrary(lib.api, handle, dlsym(handle, :__tvm_ffi_route_metadata))
end

function _route_args(ids0, weights, work)
    rows, experts = length(ids0), length(work.counts)
    1 <= rows <= 4096 || throw(ArgumentError("native routing supports 1 to 4096 assignments"))
    1 <= experts <= 1022 || throw(ArgumentError("native routing supports 1 to 1022 experts"))
    size(weights) == size(ids0) || throw(DimensionMismatch("route IDs and weights must have matching shapes"))
    counts = (rows, rows, rows, rows, rows, rows, experts, experts+1, experts+1)
    buffers = (ids0, weights, work.sorted_ids, work.src2dst, work.dst2src,
        work.gammas, work.counts, work.offsets, work.block_offsets, work.schedule)
    types = (Int32, Float32, Int32, Int32, Int32, Float32, Int32, Int32, Int32, Int32)
    for (index, (buffer, type)) in enumerate(zip(buffers, types))
        eltype(buffer) === type || throw(ArgumentError("route buffer $index needs elements of type $type"))
        strides(buffer) == F.strides_of_contiguous(size(buffer)) ||
            throw(ArgumentError("route buffer $index must be contiguous"))
    end
    length.(buffers[1:9]) == counts || throw(DimensionMismatch("invalid native route buffer sizes"))
    length(work.schedule) >= cld(rows, 128) + experts - 1 ||
        throw(DimensionMismatch("native route schedule storage is too small"))
    allunique(UInt(pointer(buffer)) for buffer in buffers) ||
        throw(ArgumentError("native routing requires distinct input and output storage"))
    return buffers, experts
end

function _submit!(lib::NativeRouteLibrary, stream::NativeStream, buffers, experts)
    views = map(buffers) do buffer
        dtype = eltype(buffer) === Float32 ? F.DLF32 : F.DLI32
        NativeTensor(buffer, dtype, Int64[length(buffer)], Int64[1])
    end
    call_tvm!(lib.api, stream, lib.route, views..., 0, experts, 128)
    return nothing
end

"""
    route_metadata!(lib, stream, ids0, weights, work)

Dispatch the single-EP native stable sort. Values in `ids0` must be zero-based
expert IDs. The linear layout is rank-within-token first, then token. The
permutations and offsets are zero-based. The caller owns disjoint device buffers
and keeps them alive until CUDA finishes. No host transfer is performed.
"""
function route_metadata!(lib::NativeRouteLibrary, stream::NativeStream, ids0, weights, work)
    stream.device.kind == 2 || throw(ArgumentError("native routing requires a CUDA stream"))
    buffers, experts = _route_args(ids0, weights, work)
    return _submit!(lib, stream, buffers, experts)
end

end

using Libdl: dlopen, dlclose, dlsym, RTLD_GLOBAL, RTLD_LOCAL, RTLD_NOW, dllist
using SHA: sha256

# These seven ELF binaries compose the validated Linux x86-64 SM120 bundle.
# Verify the full bytes before executing any of their initializers. In
# particular, a different TVM FFI library can change the host C ABI.
const _INKLING2_NATIVE_BUNDLE_FILES = (
    "libtvm_ffi.so" => "8cb7bdda84545ad7eb5294198bb02fe16930e47e4c3c6de67ab87cad19f6bb7e",
    "libcudart.so.13" => "96c42e418cec19054186b9429c321603cc190bf26a18104e19408117a2a817b0",
    "gemm_sm120.so" => "0c54ddf2836128a36228b45974692b3e87a168a235782c2b22960ce4c28ae4a2",
    "cute_sm12x_gemm.so" => "2927648bfdc119b0c5fd742827fc134311276e9cb7c6ae728dd472d810c59efc",
    "sgl_kernel_jit_inkling2_routed_quant_sm120_1152.so" => "0e9ba1c69b7fbd9d26b42434a651dc1dd9b19dded56d7e2ac4b0970404d31933",
    "sgl_kernel_jit_inkling2_routed_quant_sm120_2304.so" => "8df4e19c1dab0cff0ab95c7dbdd61d2dcccd1a5f736d4594b07a773d220a481c",
    "sgl_kernel_jit_inkling2_route.so" => "1f143a2086c08d886c0b36bb03fcad04f734b88b27ac794af3b8bc5fb92ab862",
)

struct _Inkling2NativeLibraries
    fp4::InklingNativeFP4.NativeFP4Libraries
    mxfp8::InklingNativeMXFP8.NativeMXFP8Libraries
    route::InklingNativeRoute.NativeRouteLibrary
end

# Kernel code must stay mapped after asynchronous submissions. Load the
# pinned runtime at most once per process. Workspaces belong to requests.
const _INKLING2_NATIVE_LIBRARIES = Ref{Union{Nothing,_Inkling2NativeLibraries}}(nothing)
const _INKLING2_NATIVE_LIBRARY_LOCK = ReentrantLock()

function _inkling2_native_check_library(path, digest)
    isfile(path) || throw(ArgumentError("Inkling native bundle is missing $path"))
    bytes2hex(open(sha256, path)) == digest ||
        throw(ArgumentError("Inkling native library SHA-256 mismatch for $path"))
    return path
end

function _inkling2_native_libraries(bundle::AbstractString)
    Sys.islinux() && Sys.ARCH === :x86_64 &&
        sizeof(InklingNativeFP4.TVMAny) == 16 && sizeof(InklingNativeFP4.DLTensor) == 48 ||
        throw(ArgumentError("Inkling native bundle requires the Linux x86-64 TVM FFI/DLPack ABI"))
    isdir(bundle) || throw(ArgumentError("Inkling native bundle directory does not exist: $bundle"))
    root = realpath(bundle)
    paths = map(_INKLING2_NATIVE_BUNDLE_FILES) do (name, digest)
        _inkling2_native_check_library(joinpath(root, name), digest)
    end
    return lock(_INKLING2_NATIVE_LIBRARY_LOCK) do
        existing = _INKLING2_NATIVE_LIBRARIES[]
        existing === nothing || return existing
        # Already-mapped SONAMEs may satisfy the kernels' transitive dependencies.
        # Verify these providers too before resolving the native kernel symbols.
        for (name, digest) in _INKLING2_NATIVE_BUNDLE_FILES[1:2], loaded in dllist()
            file = basename(loaded)
            if file == name || startswith(file, "$name.")
                _inkling2_native_check_library(loaded, digest)
            end
        end
        handles = Ptr{Cvoid}[]
        try
            for (i, path) in enumerate(paths)
                flags = RTLD_NOW | (i == 1 ? RTLD_GLOBAL : RTLD_LOCAL)
                push!(handles, dlopen(path, flags))
            end
            tvm, cudart, fp4_gemm, mx_gemm, quant1152, quant2304, route_gemm = handles
            api = InklingNativeFP4.native_tvm_api(tvm)
            version = Ref{Cint}(0)
            status = ccall(dlsym(cudart, :cudaRuntimeGetVersion), Cint, (Ref{Cint},), version)
            iszero(status) && version[] == 13000 ||
                throw(ArgumentError("Inkling native bundle needs CUDA Runtime 13.0 (status $status, version $(version[]))"))
            fp4 = InklingNativeFP4.NativeFP4Libraries(api, cudart, fp4_gemm, quant1152, quant2304)
            mx = InklingNativeMXFP8.NativeMXFP8Libraries(fp4, mx_gemm)
            route = InklingNativeRoute.NativeRouteLibrary(fp4, route_gemm)
            libraries = _Inkling2NativeLibraries(fp4, mx, route)
            _INKLING2_NATIVE_LIBRARIES[] = libraries
            return libraries
        catch error
            foreach(dlclose, Iterators.reverse(handles))
            throw(ArgumentError("Could not load the Inkling native bundle at $root: " * sprint(showerror, error)))
        end
    end
end
