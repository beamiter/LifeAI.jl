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

function _inkling2_submit_grouped!(weight, x, y, groups, arguments, owners, ap, bp, cp)
    blas = CUDA.CUBLAS
    handle = blas.handle()
    # Dimension and scalar arrays are host data. The matrix addresses reside
    # in GPU storage and remain live through the stream-ordered submission.
    mode = Ref{blas.cublasPointerMode_t}()
    blas.cublasGetPointerMode_v2(handle, mode)
    blas.cublasSetPointerMode_v2(handle, blas.CUBLAS_POINTER_MODE_HOST)
    try
        GC.@preserve weight x y arguments owners blas.cublasGemmGroupedBatchedEx(
            handle, arguments.transa, arguments.transb, arguments.m, arguments.n, arguments.k,
            arguments.alpha, reinterpret(Ptr{Ptr{Cvoid}}, UInt(ap)), BFloat16, arguments.k,
            reinterpret(Ptr{Ptr{Cvoid}}, UInt(bp)), BFloat16, arguments.k,
            arguments.beta, reinterpret(Ptr{Ptr{Cvoid}}, UInt(cp)), BFloat16, arguments.m,
            groups, arguments.group_sizes, blas.CUBLAS_COMPUTE_32F,
        )
    finally
        blas.cublasSetPointerMode_v2(handle, mode[])
    end
    return y
end

function _inkling2_grouped_bf16(weight, x, experts, counts,
        input=size(weight, 1), output=size(weight, 2); destination=nothing, submission=nothing,
    )
    if destination !== nothing && size(destination) != (output, size(x, 2))
        throw(DimensionMismatch("Inkling 2 grouped projection destination has the wrong size"))
    end
    y = destination === nothing ? similar(x, BFloat16, output, size(x, 2)) : destination
    groups = length(experts)
    groups == length(counts) || throw(DimensionMismatch("Inkling 2 grouped projection counts do not match its experts"))
    weight_base, input_base, output_base = UInt(pointer(weight)), UInt(pointer(x)), UInt(pointer(y))
    bytes = sizeof(BFloat16)
    if submission !== nothing && groups <= length(submission.arguments.n)
        arguments = submission.arguments
        fill!(arguments.m, Cint(output))
        fill!(arguments.k, Cint(input))
        addresses = submission.host_addresses
        offset = 0
        for (index, (expert, count)) in enumerate(zip(experts, counts))
            addresses[index] = weight_base + bytes * input * output * (expert - 1)
            addresses[groups+index] = input_base + bytes * input * offset
            addresses[2groups+index] = output_base + bytes * output * offset
            arguments.n[index] = count
            offset += count
        end
        # Ordinary host arrays are staged by CUDA.jl on upload. The same
        # stream consumes the table before the next projection overwrites it.
        table = submission.device_addresses
        copyto!(table, 1, addresses, 1, 3groups)
        return _inkling2_submit_grouped!(weight, x, y, groups, arguments, table,
            pointer(table), pointer(table, groups+1), pointer(table, 2groups+1))
    end

    offsets = cumsum([0; counts[1:end-1]])
    arguments = _inkling2_grouped_arguments(groups, output, input)
    arguments.n .= counts
    ap = bp = cp = nothing
    try
        ap = CUDA.CuArray([weight_base + bytes * input * output * (expert-1) for expert in experts])
        bp = CUDA.CuArray([input_base + bytes * input * offset for offset in offsets])
        cp = CUDA.CuArray([output_base + bytes * output * offset for offset in offsets])
        return _inkling2_submit_grouped!(weight, x, y, groups, arguments, (ap, bp, cp),
            pointer(ap), pointer(bp), pointer(cp))
    finally
        cp === nothing || CUDA.unsafe_free!(cp)
        bp === nothing || CUDA.unsafe_free!(bp)
        ap === nothing || CUDA.unsafe_free!(ap)
    end
end

_inkling2_grouped_projection(experts::LifeAI._Inkling2ResidentExperts, x, active, counts,
        workspace=nothing, destination=nothing, submission=nothing) =
    _inkling2_grouped_bf16(experts.weight, x, active, counts; destination, submission)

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
    routed = _inkling2_routed_workspace!(workspace, x, c)
    logits = routed === nothing ? layer.router * x : mul!(routed.logits, layer.router, x)
    gpu_ids = routed === nothing ? similar(x, Int32, c.top_k, tokens) : routed.ids
    gpu_factors = routed === nothing ? similar(x, Float32, c.top_k, tokens) : routed.factors
    CUDA.@cuda threads=32 blocks=tokens _inkling2_topk_kernel!(
        gpu_ids, gpu_factors, logits, layer.router_bias, c.route_scale,
    )
    submission = _inkling2_moe_submission!(routed, x, c)
    slots = submission === nothing ? Array(gpu_ids) : copyto!(submission.host_ids, gpu_ids)
    cursor = submission === nothing ? Vector{Int}(undef, c.experts) : submission.cursor
    active = submission === nothing ? Int[] : submission.active
    counts = submission === nothing ? Int[] : submission.counts
    route_count = length(slots)
    token_ids = submission === nothing ? Vector{Int32}(undef, route_count) : submission.token_ids
    fill!(cursor, 0)
    for expert in slots
        cursor[expert] += 1
    end
    empty!(active)
    empty!(counts)
    offset = 0
    # Compact in ascending expert order and reuse the histogram as cursors.
    for expert in eachindex(cursor)
        count = cursor[expert]
        if count > 0
            push!(active, expert)
            push!(counts, count)
        end
        cursor[expert] = offset
        offset += count
    end
    # The histogram is complete, so each route ID can become its packed slot.
    for token in axes(slots, 2), rank in axes(slots, 1)
        expert = slots[rank, token]
        column = (cursor[expert] += 1)
        token_ids[column] = token
        slots[rank, token] = column
    end

    packed = routed === nothing ? similar(x, BFloat16, size(x, 1), route_count) : routed.packed
    indices = routed === nothing ? CUDA.CuArray(token_ids) : copyto!(routed.indices, token_ids)
    threads = 256
    CUDA.@cuda threads=threads blocks=cld(length(packed), threads) _inkling2_resident_pack!(packed, x, indices)
    gate_output = routed === nothing ? nothing : routed.activation
    activation = _inkling2_grouped_projection(layer.gate_up, packed, active, counts, workspace, gate_output, submission)
    gate = view(activation, 1:2:size(activation,1), :)
    up = view(activation, 2:2:size(activation,1), :)
    hidden = routed === nothing ? similar(activation, BFloat16, size(gate)) : routed.hidden
    hidden .= BFloat16.(LifeAI._inkling2_softcap.(Float32.(gate), c.gate_cap) .*
        LifeAI._inkling2_sigmoid.(Float32.(gate)) .* LifeAI._inkling2_softcap.(Float32.(up), c.up_cap))
    down_output = routed === nothing ? nothing : routed.projected
    projected = _inkling2_grouped_projection(layer.down, hidden, active, counts, workspace, down_output, submission)
    out = similar(x)
    # The route IDs were copied back above and are no longer used by any kernel.
    gpu_slots = routed === nothing ? CUDA.CuArray(slots) : copyto!(routed.ids, slots)
    CUDA.@cuda threads=threads blocks=cld(length(out), threads) _inkling2_resident_combine!(
        out, projected, gpu_slots, gpu_factors,
    )
    return out
end
