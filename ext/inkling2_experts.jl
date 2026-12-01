const _INKLING2_WARP_MASK = UInt32(0xffffffff)

@inline function _inkling2_better_route(score, expert, best, best_expert)
    return (isnan(score) && !isnan(best)) || score > best ||
        ((score == best || (isnan(score) && isnan(best))) && expert < best_expert)
end

# One warp per token. Each lane scans its share of the expert scores, then
# the warp selects the next score with a stable expert-ID tie break.
function _inkling2_topk_kernel!(ids, weights, logits, bias, route_scale)
    lane = CUDA.threadIdx().x
    token = CUDA.blockIdx().x
    used = UInt32(0)
    total = 0f0
    for rank in Int32(1):Int32(size(ids, 1))
        best_id = typemax(Int32)
        best = -Inf32
        score = 0f0
        expert = lane
        group = UInt32(0)
        while expert <= size(logits, 1)
            if iszero(used & (UInt32(1) << group))
                @inbounds raw = LifeAI._inkling2_sigmoid(logits[expert, token])
                @inbounds adjusted = raw + bias[expert]
                if _inkling2_better_route(adjusted, expert, best, best_id)
                    best, best_id, score = adjusted, expert, raw
                end
            end
            expert += Int32(32)
            group += UInt32(1)
        end
        for offset in (16, 8, 4, 2, 1)
            other = CUDA.shfl_down_sync(_INKLING2_WARP_MASK, best, offset)
            other_id = CUDA.shfl_down_sync(_INKLING2_WARP_MASK, best_id, offset)
            other_score = CUDA.shfl_down_sync(_INKLING2_WARP_MASK, score, offset)
            if _inkling2_better_route(other, other_id, best, best_id)
                best, best_id, score = other, other_id, other_score
            end
        end
        selected = CUDA.shfl_sync(_INKLING2_WARP_MASK, best_id, 1)
        zero_based = selected - Int32(1)
        if zero_based % Int32(32) == lane - Int32(1)
            used |= UInt32(1) << UInt32(zero_based ÷ Int32(32))
        end
        if lane == Int32(1)
            @inbounds ids[rank, token] = selected
            @inbounds weights[rank, token] = score
            total += score
        end
    end
    if lane == Int32(1)
        normalization = route_scale / (total + 1f-20)
        # Match the reference's ascending expert order when accumulating.
        @inbounds for rank in Int32(1):Int32(size(ids, 1))
            expert = ids[rank, token]
            weight = weights[rank, token] * normalization
            slot = rank
            while slot > 1 && ids[slot-1, token] > expert
                ids[slot, token] = ids[slot-1, token]
                weights[slot, token] = weights[slot-1, token]
                slot -= Int32(1)
            end
            ids[slot, token] = expert
            weights[slot, token] = weight
        end
    end
    return
end

@inline function _inkling2_warp_sum(value)
    value += CUDA.shfl_down_sync(_INKLING2_WARP_MASK, value, 16)
    value += CUDA.shfl_down_sync(_INKLING2_WARP_MASK, value, 8)
    value += CUDA.shfl_down_sync(_INKLING2_WARP_MASK, value, 4)
    value += CUDA.shfl_down_sync(_INKLING2_WARP_MASK, value, 2)
    return value + CUDA.shfl_down_sync(_INKLING2_WARP_MASK, value, 1)
end

@inline function _inkling2_dot_nvfp4(
        packed, scales, factors, input, column, expert, row, lane, ::Val{Gated},
    ) where {Gated}
    gate, up = 0f0, 0f0
    i = lane
    @inbounds factor = factors[expert]
    @inbounds while i <= size(packed, 1)
        low = input[2i-1, column]
        high = input[2i, column]
        block = (i-1) ÷ Int32(8) + Int32(1)
        code = packed[i, row, expert]
        scale = LifeAI._nvfp4_decode_e4m3(scales[block, row, expert])
        w_low = (LifeAI._nvfp4_decode_e2m1(code & 0x0f) * scale) * factor
        w_high = (LifeAI._nvfp4_decode_e2m1(code >> 4) * scale) * factor
        gate = muladd(low, w_low, gate)
        gate = muladd(high, w_high, gate)
        if Gated
            code_up = packed[i, row+1, expert]
            scale_up = LifeAI._nvfp4_decode_e4m3(scales[block, row+1, expert])
            u_low = (LifeAI._nvfp4_decode_e2m1(code_up & 0x0f) * scale_up) * factor
            u_high = (LifeAI._nvfp4_decode_e2m1(code_up >> 4) * scale_up) * factor
            up = muladd(low, u_low, up)
            up = muladd(high, u_high, up)
        end
        i += Int32(32)
    end
    return gate, up
end

@inline function _inkling2_dot_mxfp8(
        packed, scales, input, column, expert, row, lane, ::Val{Gated},
    ) where {Gated}
    gate, up = 0f0, 0f0
    i = lane
    @inbounds while i <= size(packed, 1)
        x = input[i, column]
        block = (i-1) ÷ Int32(32) + Int32(1)
        w = LifeAI._inkling2_mxfp8_value(packed[i, row, expert], scales[block, row, expert])
        gate = muladd(x, w, gate)
        if Gated
            u = LifeAI._inkling2_mxfp8_value(packed[i, row+1, expert], scales[block, row+1, expert])
            up = muladd(x, u, up)
        end
        i += Int32(32)
    end
    return gate, up
end

function _inkling2_packed_gemv_kernel!(
        output, input, packed, scales, factors, route_ids, gate_cap, up_cap,
        gated::Val{Gated},
    ) where {Gated}
    index = CUDA.threadIdx().x - Int32(1)
    lane = index % Int32(32) + Int32(1)
    warps = CUDA.blockDim().x ÷ Int32(32)
    row = (CUDA.blockIdx().x-Int32(1)) * warps + index ÷ Int32(32) + Int32(1)
    route = CUDA.blockIdx().y
    if row <= size(output, 1)
        @inbounds expert = route_ids[route, 1]
        weight_row = Gated ? 2row - Int32(1) : row
        column = Gated ? Int32(1) : route
        gate, up = if factors === nothing
            _inkling2_dot_mxfp8(packed, scales, input, column, expert, weight_row, lane, gated)
        else
            _inkling2_dot_nvfp4(packed, scales, factors, input, column, expert, weight_row, lane, gated)
        end
        gate = _inkling2_warp_sum(gate)
        if Gated
            up = _inkling2_warp_sum(up)
            gate = LifeAI._inkling2_softcap(gate, gate_cap) * LifeAI._inkling2_sigmoid(gate) *
                LifeAI._inkling2_softcap(up, up_cap)
        end
        if lane == Int32(1)
            @inbounds output[row, route] = gate
        end
    end
    return
end

function _inkling2_combine_kernel!(output, routed, weights)
    row = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    if row <= size(output, 1)
        value = 0f0
        @inbounds for route in Int32(1):Int32(size(routed, 2))
            value += routed[row, route] * weights[route, 1]
        end
        @inbounds output[row, 1] = value
    end
    return
end

_inkling2_packed_factors(experts::LifeAI._Inkling2NVFP4Experts) = experts.device_factors
_inkling2_packed_factors(::LifeAI._Inkling2MXFP8Experts) = nothing

function _inkling2_packed_gemv!(output, input, experts, ids, gate_cap, up_cap, gated)
    factors = _inkling2_packed_factors(experts)
    threads = 128
    blocks = (cld(size(output, 1), threads ÷ 32), size(ids, 1))
    CUDA.@cuda threads=threads blocks=blocks _inkling2_packed_gemv_kernel!(
        output, input, experts.packed, experts.scales, factors, ids, gate_cap, up_cap, gated,
    )
    return output
end

function _inkling2_packed_decode_moe(model, layer, x)
    config = model.config.text
    slots = config.top_k
    logits = layer.router * x
    ids = similar(logits, Int32, (slots, 1))
    scores = similar(logits, Float32, (slots, 1))
    hidden = similar(x, Float32, (config.intermediate, slots))
    routed = similar(x, Float32, (size(x, 1), slots))
    output = similar(x)
    try
        CUDA.@cuda threads=32 _inkling2_topk_kernel!(
            ids, scores, logits, layer.router_bias, config.route_scale,
        )
        _inkling2_packed_gemv!(hidden, x, layer.gate_up, ids, config.gate_cap, config.up_cap, Val(true))
        _inkling2_packed_gemv!(routed, hidden, layer.down, ids, config.gate_cap, config.up_cap, Val(false))
        CUDA.@cuda threads=128 blocks=cld(size(x, 1), 128) _inkling2_combine_kernel!(output, routed, scores)
    finally
        CUDA.unsafe_free!(routed)
        CUDA.unsafe_free!(hidden)
        CUDA.unsafe_free!(scores)
        CUDA.unsafe_free!(ids)
        CUDA.unsafe_free!(logits)
    end
    return output
end

_inkling2_cuda_packed(experts::LifeAI._Inkling2NVFP4Experts) =
    experts.packed isa CUDA.CuArray && experts.device_factors isa CUDA.CuArray
_inkling2_cuda_packed(experts::LifeAI._Inkling2MXFP8Experts) = experts.packed isa CUDA.CuArray
_inkling2_cuda_packed(::Any) = false

mutable struct _Inkling2PrefillWorkspace{A<:CUDA.CuVector{BFloat16}}
    buffer::A
end

function LifeAI._inkling2_prefill_workspace(model, x::CUDA.CuMatrix{Float32})
    model.text.expert_backend === :packed && size(x, 2) >= 16 &&
        model.config.text.experts <= 1024 && _inkling2_grouped_supported() || return nothing
    return _Inkling2PrefillWorkspace(similar(x, BFloat16, 0))
end

LifeAI._inkling2_release_prefill_workspace!(workspace::_Inkling2PrefillWorkspace) =
    CUDA.unsafe_free!(workspace.buffer)

function LifeAI._inkling2_moe(model, layer, x::CUDA.CuArray{Float32,2}, shifts, workspace=nothing)
    if model.config.text.experts <= 1024 && layer.router_bias isa CUDA.CuArray &&
            _inkling2_cuda_packed(layer.gate_up) && _inkling2_cuda_packed(layer.down)
        tokens = size(x, 2)
        tokens == 1 && return _inkling2_packed_decode_moe(model, layer, x)
        if tokens >= 16 && _inkling2_grouped_supported()
            return LifeAI._inkling2_resident_moe(model, layer, x, workspace)
        end
    end
    return invoke(LifeAI._inkling2_moe, Tuple{Any,Any,Any,Any}, model, layer, x, shifts)
end

# E2M1 and the serialized unsigned E4M3 magnitude are exact binary
# fractions. Construct Float32 bits directly before doing the same scale
# multiplications and BF16 rounding as the reference.
@inline function _inkling2_stage_e2m1(code)
    bits = UInt32(code)
    exponent = (bits >> 1) & UInt32(3)
    fraction = bits & UInt32(1)
    magnitude = iszero(exponent) ? fraction * UInt32(0x3f000000) :
        ((exponent + UInt32(126)) << 23) | (fraction << 22)
    return reinterpret(Float32, magnitude | ((bits & UInt32(8)) << 28))
end

@inline function _inkling2_stage_e4m3(code)
    bits = UInt32(code)
    exponent = bits >> 3
    fraction = bits & UInt32(7)
    return iszero(exponent) ? Float32(fraction) * 0.001953125f0 :
        reinterpret(Float32, ((exponent + UInt32(120)) << 23) | (fraction << 20))
end

@inline function _inkling2_stage_mxfp8(code, scale)
    magnitude = code & 0x7f
    magnitude == 0x7f && return NaN32
    value = _inkling2_stage_e4m3(magnitude) * scale
    return iszero(code & 0x80) ? value : -value
end

@inline function _inkling2_stage_pair(low, high)
    a = UInt32(reinterpret(UInt16, BFloat16(low)))
    b = UInt32(reinterpret(UInt16, BFloat16(high)))
    return a | (b << 16)
end

function _inkling2_stage_active_kernel!(staged, packed, scales, factors, active)
    group = CUDA.blockIdx().y
    @inbounds expert = active[group]
    output_pairs = reinterpret(UInt32, staged)
    input_pairs = factors === nothing ? reinterpret(UInt16, packed) : packed
    items = size(input_pairs, 1) * size(input_pairs, 2)
    scale_count = size(scales, 1) * size(scales, 2)
    source = items * (expert - 1)
    destination = items * (group - 1)
    scale_base = scale_count * (expert - 1)
    @inbounds factor = factors === nothing ? 1f0 : factors[expert]
    offset = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    stride = CUDA.blockDim().x * CUDA.gridDim().x
    # Every row is aligned to the format's scale block. The flat scale index
    # therefore needs no division by the projection width or output size.
    @inbounds while offset <= items
        code = input_pairs[source + offset]
        if factors === nothing
            scale_code = scales[scale_base + ((offset - 1) >> 4) + 1]
            exponent = UInt32(scale_code)
            scale = reinterpret(Float32, iszero(exponent) ? UInt32(0x00400000) : exponent << 23)
            low = _inkling2_stage_mxfp8(UInt8(code & 0xff), scale)
            high = _inkling2_stage_mxfp8(UInt8(code >> 8), scale)
        else
            scale = _inkling2_stage_e4m3(scales[scale_base + ((offset - 1) >> 3) + 1])
            low = (_inkling2_stage_e2m1(code & 0x0f) * scale) * factor
            high = (_inkling2_stage_e2m1(code >> 4) * scale) * factor
        end
        output_pairs[destination + offset] = _inkling2_stage_pair(low, high)
        offset += stride
    end
    return nothing
end

_inkling2_staging_buffer(x, dims, ::Nothing, limit) = similar(x, BFloat16, dims)

function _inkling2_staging_buffer(x, dims, workspace::_Inkling2PrefillWorkspace, limit)
    required = prod(dims)
    allocated = length(workspace.buffer)
    if allocated < required
        # Grow toward the full projection size without reserving it for a
        # sparse first set of routes.
        capacity = max(required, min(limit, allocated + allocated ÷ 2))
        # Packed BF16 writes reinterpret the flat owner in 32-bit pairs.
        expanded = similar(x, BFloat16, capacity + isodd(capacity))
        CUDA.unsafe_free!(workspace.buffer)
        workspace.buffer = expanded
    end
    return workspace.buffer
end

function _inkling2_stage_storage(experts, x, active, workspace)
    _inkling2_cuda_packed(experts) || throw(ArgumentError("packed staging requires CUDA expert storage"))
    width, rows, count = size(experts.packed)
    factors = _inkling2_packed_factors(experts)
    block_width = factors === nothing ? 32 : 8
    expanded_width = factors === nothing ? width : 2width
    size(x, 1) == expanded_width || throw(DimensionMismatch("Inkling 2 expert input width mismatch"))
    width % block_width == 0 && size(experts.scales) == (width ÷ block_width, rows, count) ||
        throw(DimensionMismatch("Inkling 2 expert scale blocks do not match the input width"))
    all(expert -> 1 <= expert <= count, active) || throw(ArgumentError("Inkling 2 expert ID out of range"))
    groups = length(active)
    dims = (expanded_width, rows, groups)
    staged = _inkling2_staging_buffer(x, dims, workspace, expanded_width * rows * count)
    groups == 0 && return staged, dims
    ids = nothing
    try
        ids = CUDA.CuArray(collect(Int32, active))
        threads = 256
        # Enough blocks to cover the GPU even when few experts receive tokens.
        items = (expanded_width ÷ 2) * rows
        blocks = (min(cld(items, threads), cld(8192, groups)), groups)
        CUDA.@cuda threads=threads blocks=blocks _inkling2_stage_active_kernel!(
            staged, experts.packed, experts.scales, factors, ids,
        )
        return staged, dims
    catch
        workspace === nothing && CUDA.unsafe_free!(staged)
        rethrow()
    finally
        ids === nothing || CUDA.unsafe_free!(ids)
    end
end

function _inkling2_stage_active(experts, x, active, workspace=nothing)
    staged, dims = _inkling2_stage_storage(experts, x, active, workspace)
    workspace === nothing && return staged
    required = prod(dims)
    length(staged) == required && return reshape(staged, dims)
    prefix = view(staged, 1:required)
    try
        return reshape(prefix, dims)
    finally
        CUDA.unsafe_free!(prefix)
    end
end

function _inkling2_grouped_projection(
        experts::Union{LifeAI._Inkling2NVFP4Experts{<:CUDA.CuArray},
            LifeAI._Inkling2MXFP8Experts{<:CUDA.CuArray}}, x, active, counts, workspace=nothing,
    )
    staged, dims = _inkling2_stage_storage(experts, x, active, workspace)
    try
        # Both the expansion and GEMM use the submitting stream. The GEMM
        # only needs the staging address and matrix dimensions.
        return _inkling2_grouped_bf16(staged, x, eachindex(active), counts, dims[1], dims[2])
    finally
        workspace === nothing && CUDA.unsafe_free!(staged)
    end
end
