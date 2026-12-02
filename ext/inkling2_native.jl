using LinearAlgebra: mul!
using .InklingNativeFP4: NativeStream, nvfp4_quantize!, nvfp4_swiglu_quantize!, nvfp4_grouped_gemm!
using .InklingNativeMXFP8: mxfp8_scale_rows, mxfp8_weight_scale_words, mxfp8_quantize!,
    mxfp8_swiglu_quantize!, mxfp8_grouped_gemm!
using .InklingNativeRoute: route_metadata!

struct _Inkling2NativeFP4Plan{G,D}
    gate::G
    down::D
end

struct _Inkling2NativeMXFP8Plan{G,D}
    gate::G
    down::D
end

struct _Inkling2NativeWorkspace{C,F,M,R}
    common::C
    fp4::F
    mxfp8::M
    route::R
    stream::NativeStream
    owners::Vector{CUDA.CuArray}
end

_inkling2_native_tokens(tokens) = tokens in (128, 512)

function LifeAI._inkling2_load_native_runtime(device, library_dir::AbstractString)
    probe = device(zeros(Float32, 0, 0))
    probe isa CUDA.CuArray{Float32,2,CUDA.CUDACore.DeviceMemory} ||
        throw(ArgumentError("Inkling 2 native experts require CUDA device memory"))
    dev = CUDA.device()
    CUDA.capability(dev) == v"12.0" ||
        throw(ArgumentError("Inkling 2 native experts require SM120 (compute capability 12.0)"))
    Threads.nthreads() == 1 && !CUDA.CUDACore.use_nonblocking_synchronization ||
        throw(ArgumentError("Inkling 2 native experts require one Julia thread and CUDA blocking synchronization"))
    ctx = CUDA.context()
    CUDA.context(probe) == ctx || throw(ArgumentError("Inkling 2 native device does not match the active CUDA context"))
    libraries = _inkling2_native_libraries(library_dir)
    sm_count = Int(CUDA.attribute(dev, CUDA.DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT))
    return (; libraries, device=dev, context=ctx, sm_count)
end

function _inkling2_native_swizzle!(destination, source)
    index = (CUDA.blockIdx().x-1) * CUDA.blockDim().x + CUDA.threadIdx().x-1
    stride = CUDA.blockDim().x * CUDA.gridDim().x
    width, rows = size(source,1), size(source,2)
    slice = width * rows
    while index < length(source)
        expert = index ÷ slice
        row = (index ÷ width) % rows
        block = index % width
        offset = _native_fp4_scale_offset(row, block, width)
        @inbounds destination[expert*slice+offset] = source[index+1]
        index += stride
    end
    return
end

function _inkling2_native_fp4_projection(experts::LifeAI._Inkling2NVFP4Experts, input, output, count)
    size(experts.packed) == (input÷2, output, count) &&
        size(experts.scales) == (input÷16, output, count) ||
        throw(DimensionMismatch("Inkling 2 native NVFP4 projection has unexpected geometry"))
    scales = experts.native_scales
    scales === nothing && throw(ArgumentError("Inkling 2 native NVFP4 projection requires original outer scales"))
    scale = similar(experts.scales)
    CUDA.@cuda threads=256 blocks=min(cld(length(scale),256),4096) _inkling2_native_swizzle!(
        scale, experts.scales)
    return (; packed=experts.packed, scale, scales.amax, scales.denominator)
end

function _inkling2_native_mxfp8_projection(experts::LifeAI._Inkling2MXFP8Experts, input, output, count)
    size(experts.packed) == (input, output, count) &&
        size(experts.scales) == (input÷32, output, count) ||
        throw(DimensionMismatch("Inkling 2 native MXFP8 projection has unexpected geometry"))
    return mxfp8_weight_scale_words(experts.scales)
end

function LifeAI._inkling2_prepare_native_experts(model::LifeAI.Inkling2MiniModel, runtime::NamedTuple)
    c = model.config.text
    (c.hidden, c.intermediate, c.experts, c.top_k) == (2304, 1152, 128, 8) ||
        throw(ArgumentError("Inkling 2 native experts require the released expert geometry"))
    layers = IdDict{Any,Union{_Inkling2NativeFP4Plan,_Inkling2NativeMXFP8Plan}}()
    for layer in model.text.layers
        gate, down = layer.gate_up, layer.down
        if gate isa LifeAI._Inkling2NVFP4Experts && down isa LifeAI._Inkling2NVFP4Experts
            layers[gate] = _Inkling2NativeFP4Plan(
                _inkling2_native_fp4_projection(gate, c.hidden, 2c.intermediate, c.experts),
                _inkling2_native_fp4_projection(down, c.intermediate, c.hidden, c.experts))
        elseif gate isa LifeAI._Inkling2MXFP8Experts && down isa LifeAI._Inkling2MXFP8Experts
            layers[gate] = _Inkling2NativeMXFP8Plan(
                _inkling2_native_mxfp8_projection(gate, c.hidden, 2c.intermediate, c.experts),
                _inkling2_native_mxfp8_projection(down, c.intermediate, c.hidden, c.experts))
        else
            throw(ArgumentError("Inkling 2 native experts require a matched NVFP4 or MXFP8 layer"))
        end
    end
    text = merge(model.text, (; native=(; runtime, layers)))
    return LifeAI.Inkling2MiniModel(model.config, text, model.vision, model.device)
end

function _inkling2_native_workspace(model, x)
    runtime = model.text.native.runtime
    CUDA.context() == runtime.context == CUDA.context(x) ||
        throw(ArgumentError("Inkling 2 native input and model must share the active CUDA context"))
    stream = NativeStream(CUDA.deviceid(runtime.device),
        Base.unsafe_convert(CUDA.CUDACore.CUstream, CUDA.stream()))
    c = model.config.text
    tokens = size(x,2)
    rows = tokens * c.top_k
    scale_rows = cld(rows + 127c.experts, 128) * 128
    scale_words = mxfp8_scale_rows(rows, c.experts)
    owners = CUDA.CuArray[]
    function alloc(::Type{T}, dims...) where {T}
        array = similar(x, T, dims)
        push!(owners, array)
        return array
    end
    try
        common = (;
            x=alloc(BFloat16,c.hidden,tokens), logits=alloc(Float32,c.experts,tokens),
            ids=alloc(Int32,c.top_k,tokens), factors=alloc(Float32,c.top_k,tokens),
            acc1=alloc(BFloat16,2c.intermediate,rows), acc2=alloc(BFloat16,c.hidden,rows))
        route = (;
            ids0=alloc(Int32,c.top_k,tokens), sorted_ids=alloc(Int32,rows),
            counts=alloc(Int32,c.experts), block_offsets=alloc(Int32,c.experts+1),
            schedule=alloc(Int32,cld(rows,128)+c.experts-1),
            src2dst=alloc(Int32,rows), dst2src=alloc(Int32,rows),
            gammas=alloc(Float32,rows), offsets=alloc(Int32,c.experts+1))
        fp4 = (;
            values1=alloc(UInt8,c.hidden÷2,rows), scales1=alloc(UInt8,c.hidden÷16,scale_rows),
            amax1=alloc(Float32,rows),
            values2=alloc(UInt8,c.intermediate÷2,rows), scales2=alloc(UInt8,c.intermediate÷16,scale_rows),
            amax2=alloc(Float32,rows), alpha=alloc(Float32,0),
            scratch_int=alloc(UInt8,40<<20), scratch_float=alloc(UInt8,40<<20))
        mxfp8 = (;
            values1=alloc(UInt8,c.hidden,rows), scales1=alloc(Int32,scale_words,c.hidden÷128),
            values2=alloc(UInt8,c.intermediate,rows), scales2=alloc(Int32,scale_words,c.intermediate÷128))
        return _Inkling2NativeWorkspace(common, fp4, mxfp8, route, stream, owners)
    catch
        foreach(CUDA.unsafe_free!, owners)
        rethrow()
    end
end

function LifeAI._inkling2_release_prefill_workspace!(work::_Inkling2NativeWorkspace)
    foreach(CUDA.unsafe_free!, work.owners)
    empty!(work.owners)
    return nothing
end

function _inkling2_native_combine_fp4!(out, values, amax, w_amax, denominator, ids, inverse)
    index = (CUDA.blockIdx().x-1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if index <= length(out)
        width = size(out,1)
        token = (index-1) ÷ width + 1
        feature = (index-1) % width + 1
        sum = 0f0
        @inbounds reciprocal = 1f0 / (1536f0*denominator[1])
        @inbounds for rank in axes(ids,1)
            row = inverse[rank+(token-1)*size(ids,1)] + 1
            expert = ids[rank,token]
            scale = (amax[row] * w_amax[expert]) * reciprocal
            sum += Float32(BFloat16(Float32(values[feature,row]) * scale))
        end
        @inbounds out[index] = Float32(BFloat16(sum))
    end
    return
end

function _inkling2_native_combine_mxfp8!(out, values, inverse, top_k)
    index = (CUDA.blockIdx().x-1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if index <= length(out)
        width = size(out,1)
        token = (index-1) ÷ width
        feature = (index-1) % width + 1
        sum = 0f0
        @inbounds for rank in 1:top_k
            row = inverse[token*top_k+rank] + 1
            sum += Float32(values[feature,row])
        end
        @inbounds out[index] = Float32(BFloat16(sum))
    end
    return
end

function _inkling2_native_forward!(out, work, plan::_Inkling2NativeFP4Plan, layer, runtime, c)
    lib, stream = runtime.libraries.fp4, work.stream
    shared, fp4, route = work.common, work.fp4, work.route
    gate, down = plan.gate, plan.down
    tile_k = size(out,2) == 128 ? 128 : 256
    nvfp4_quantize!(lib,stream,shared.x,route.dst2src,fp4.values1,fp4.scales1,
        fp4.amax1,route.offsets,c.top_k,runtime.sm_count)
    nvfp4_grouped_gemm!(lib,stream,fp4.scratch_int,fp4.scratch_float,fp4.values1,
        gate.packed,fp4.scales1,gate.scale,shared.acc1,fp4.alpha,route.offsets;tile_k)
    nvfp4_swiglu_quantize!(lib,stream,shared.acc1,fp4.amax1,gate.amax,gate.denominator,
        route.gammas,fp4.values2,fp4.scales2,fp4.amax2,route.offsets,c.gate_cap,c.up_cap,runtime.sm_count)
    nvfp4_grouped_gemm!(lib,stream,fp4.scratch_int,fp4.scratch_float,fp4.values2,
        down.packed,fp4.scales2,down.scale,shared.acc2,fp4.alpha,route.offsets;tile_k)
    CUDA.@cuda threads=256 blocks=cld(length(out),256) _inkling2_native_combine_fp4!(
        out,shared.acc2,fp4.amax2,down.amax,down.denominator,shared.ids,route.src2dst)
    return out
end

function _inkling2_native_forward!(out, work, plan::_Inkling2NativeMXFP8Plan, layer, runtime, c)
    lib, stream = runtime.libraries.mxfp8, work.stream
    shared, fp8, route = work.common, work.mxfp8, work.route
    fill!(fp8.scales1,0)
    fill!(fp8.scales2,0)
    mxfp8_quantize!(lib,stream,shared.x,route.dst2src,fp8.values1,fp8.scales1,
        route.offsets,c.top_k,runtime.sm_count)
    mxfp8_grouped_gemm!(lib,stream,fp8.values1,layer.gate_up.packed,fp8.scales1,plan.gate,
        shared.acc1,route.offsets)
    mxfp8_swiglu_quantize!(lib,stream,shared.acc1,route.gammas,fp8.values2,fp8.scales2,
        route.offsets,c.gate_cap,c.up_cap,runtime.sm_count)
    mxfp8_grouped_gemm!(lib,stream,fp8.values2,layer.down.packed,fp8.scales2,plan.down,
        shared.acc2,route.offsets)
    CUDA.@cuda threads=256 blocks=cld(length(out),256) _inkling2_native_combine_mxfp8!(
        out,shared.acc2,route.src2dst,c.top_k)
    return out
end

function LifeAI._inkling2_moe(model, layer, x::CUDA.CuMatrix{Float32}, shifts, work::_Inkling2NativeWorkspace)
    native = model.text.native
    runtime = native.runtime
    c = model.config.text
    shared, route = work.common, work.route
    mul!(shared.logits,layer.router,x)
    CUDA.@cuda threads=32 blocks=size(x,2) _inkling2_topk_kernel!(
        shared.ids,shared.factors,shared.logits,layer.router_bias,c.route_scale)
    route.ids0 .= shared.ids .- Int32(1)
    route_metadata!(runtime.libraries.route,work.stream,route.ids0,shared.factors,route)
    shared.x .= BFloat16.(x)
    return _inkling2_native_forward!(similar(x), work, native.layers[layer.gate_up], layer, runtime, c)
end
