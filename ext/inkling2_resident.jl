function LifeAI._inkling2_resident_experts(experts::LifeAI._Inkling2NVFP4Experts{<:CUDA.CuArray})
    _inkling2_grouped_supported() ||
        throw(ArgumentError("Inkling 2 BF16 experts require CUDA capability 8.0 and cuBLAS 12.5 or newer"))
    blocks, output, count = size(experts.scales)
    codes = reshape(experts.packed, 1, 8, blocks, output, count)
    scales = reshape(experts.scales, 1, 1, blocks, output, count)
    factors = reshape(experts.device_factors, 1, 1, 1, 1, count)
    shifts = reshape(CUDA.CuArray(UInt8[0, 4]), 2, 1, 1, 1, 1)
    weight = BFloat16.(LifeAI._nvfp4_decode_e2m1.((codes .>> shifts) .& 0x0f) .*
        LifeAI._nvfp4_decode_e4m3.(scales) .* factors)
    return LifeAI._Inkling2ResidentExperts(reshape(weight, 16blocks, output, count))
end

function LifeAI._inkling2_resident_experts(experts::LifeAI._Inkling2MXFP8Experts{<:CUDA.CuArray})
    _inkling2_grouped_supported() ||
        throw(ArgumentError("Inkling 2 BF16 experts require CUDA capability 8.0 and cuBLAS 12.5 or newer"))
    blocks, output, count = size(experts.scales)
    codes = reshape(experts.packed, 32, blocks, output, count)
    scales = reshape(experts.scales, 1, blocks, output, count)
    weight = BFloat16.(LifeAI._inkling2_mxfp8_value.(codes, scales))
    return LifeAI._Inkling2ResidentExperts(reshape(weight, 32blocks, output, count))
end

_inkling2_grouped_supported() = CUDA.capability(CUDA.device()) >= v"8.0" &&
    CUDA.CUBLAS.version() >= v"12.5"

function _inkling2_grouped_bf16(weight, x, experts, counts,
        input=size(weight, 1), output=size(weight, 2),
    )
    y = similar(x, BFloat16, output, size(x, 2))
    offsets = cumsum([0; counts[1:end-1]])
    weight_base, input_base, output_base = UInt(pointer(weight)), UInt(pointer(x)), UInt(pointer(y))
    bytes = sizeof(BFloat16)
    ap = CUDA.CuArray([weight_base + bytes * input * output * (expert-1) for expert in experts])
    bp = CUDA.CuArray([input_base + bytes * input * offset for offset in offsets])
    cp = CUDA.CuArray([output_base + bytes * output * offset for offset in offsets])
    blas = CUDA.CUBLAS
    handle = blas.handle()
    groups = length(experts)
    # The grouped API requires host scalars and device matrix address lists.
    # CUDA.jl normally selects device scalar mode on this handle.
    mode = Ref{blas.cublasPointerMode_t}()
    blas.cublasGetPointerMode_v2(handle, mode)
    blas.cublasSetPointerMode_v2(handle, blas.CUBLAS_POINTER_MODE_HOST)
    try
        GC.@preserve weight x y ap bp cp blas.cublasGemmGroupedBatchedEx(
            handle, fill(blas.CUBLAS_OP_T, groups), fill(blas.CUBLAS_OP_N, groups),
            fill(Cint(output), groups), Cint.(counts), fill(Cint(input), groups),
            fill(1f0, groups), reinterpret(Ptr{Ptr{Cvoid}}, UInt(pointer(ap))),
            BFloat16, fill(Cint(input), groups),
            reinterpret(Ptr{Ptr{Cvoid}}, UInt(pointer(bp))), BFloat16,
            fill(Cint(input), groups), fill(0f0, groups),
            reinterpret(Ptr{Ptr{Cvoid}}, UInt(pointer(cp))), BFloat16,
            fill(Cint(output), groups), groups, fill(Cint(1), groups), blas.CUBLAS_COMPUTE_32F,
        )
    finally
        blas.cublasSetPointerMode_v2(handle, mode[])
        CUDA.unsafe_free!(ap)
        CUDA.unsafe_free!(bp)
        CUDA.unsafe_free!(cp)
    end
    return y
end

_inkling2_grouped_projection(experts::LifeAI._Inkling2ResidentExperts, x, active, counts, workspace=nothing) =
    _inkling2_grouped_bf16(experts.weight, x, active, counts)

function _inkling2_resident_pack!(packed, x, token_ids)
    i = (CUDA.blockIdx().x-1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= length(packed)
        row = (i-1) % size(packed, 1) + 1
        column = (i-1) ÷ size(packed, 1) + 1
        @inbounds packed[i] = BFloat16(x[row,token_ids[column]])
    end
    return nothing
end

function _inkling2_resident_combine!(out, projected, slots, factors)
    i = (CUDA.blockIdx().x-1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if i <= length(out)
        row = (i-1) % size(out, 1) + 1
        column = (i-1) ÷ size(out, 1) + 1
        result = 0f0
        for route in axes(slots, 1)
            @inbounds result += Float32(projected[row,slots[route,column]]) * factors[route,column]
        end
        @inbounds out[i] = result
    end
    return nothing
end

function LifeAI._inkling2_resident_moe(model, layer, x::CUDA.CuMatrix{Float32}, workspace=nothing)
    c = model.config.text
    tokens = size(x, 2)
    logits = layer.router * x
    gpu_ids = similar(x, Int32, c.top_k, tokens)
    gpu_factors = similar(x, Float32, c.top_k, tokens)
    CUDA.@cuda threads=32 blocks=tokens _inkling2_topk_kernel!(
        gpu_ids, gpu_factors, logits, layer.router_bias, c.route_scale,
    )
    ids = Array(gpu_ids)
    counts_by_expert = zeros(Int, c.experts)
    for expert in ids
        counts_by_expert[expert] += 1
    end
    active = findall(>(0), counts_by_expert)
    counts = counts_by_expert[active]
    next = cumsum(counts_by_expert) - counts_by_expert
    route_count = length(ids)
    slots = Matrix{Int32}(undef, size(ids))
    token_ids = Vector{Int32}(undef, route_count)
    for token in axes(ids,2), rank in axes(ids,1)
        expert = ids[rank,token]
        column = (next[expert] += 1)
        token_ids[column] = token
        slots[rank,token] = column
    end

    packed = similar(x, BFloat16, size(x, 1), route_count)
    indices = CUDA.CuArray(token_ids)
    threads = 256
    CUDA.@cuda threads=threads blocks=cld(length(packed), threads) _inkling2_resident_pack!(packed, x, indices)
    activation = _inkling2_grouped_projection(layer.gate_up, packed, active, counts, workspace)
    gate = view(activation, 1:2:size(activation,1), :)
    up = view(activation, 2:2:size(activation,1), :)
    hidden = BFloat16.(LifeAI._inkling2_softcap.(Float32.(gate), c.gate_cap) .*
        LifeAI._inkling2_sigmoid.(Float32.(gate)) .* LifeAI._inkling2_softcap.(Float32.(up), c.up_cap))
    projected = _inkling2_grouped_projection(layer.down, hidden, active, counts, workspace)
    out = similar(x)
    gpu_slots = CUDA.CuArray(slots)
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _inkling2_resident_combine!(
        out, projected, gpu_slots, gpu_factors,
    )
    return out
end
