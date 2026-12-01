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

function LifeAI._inkling2_moe(model, layer, x::CUDA.CuArray{Float32,2}, shifts)
    if model.config.text.experts <= 1024 && layer.router_bias isa CUDA.CuArray &&
            _inkling2_cuda_packed(layer.gate_up) && _inkling2_cuda_packed(layer.down)
        tokens = size(x, 2)
        tokens == 1 && return _inkling2_packed_decode_moe(model, layer, x)
        if tokens >= 16 && _inkling2_grouped_supported()
            return LifeAI._inkling2_resident_moe(model, layer, x)
        end
    end
    return invoke(LifeAI._inkling2_moe, Tuple{Any,Any,Any,Any}, model, layer, x, shifts)
end

# Stage only the experts that receive tokens in this projection. Preserve the
# serialized input-major layout expected by the grouped transpose GEMM.
function _inkling2_stage_active_kernel!(staged, packed, scales, factors, active)
    i = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    stride = CUDA.blockDim().x * CUDA.gridDim().x
    width = Int32(size(packed, 1))
    rows = Int32(size(packed, 2))
    elements = width * rows * Int32(length(active))
    @inbounds while i <= elements
        input = (i - Int32(1)) % width + Int32(1)
        column = (i - Int32(1)) ÷ width
        row = column % rows + Int32(1)
        expert = active[column ÷ rows + Int32(1)]
        code = packed[input, row, expert]
        if factors === nothing
            block = (input - Int32(1)) ÷ Int32(32) + Int32(1)
            staged[i] = BFloat16(LifeAI._inkling2_mxfp8_value(code, scales[block, row, expert]))
        else
            block = (input - Int32(1)) ÷ Int32(8) + Int32(1)
            scale = LifeAI._nvfp4_decode_e4m3(scales[block, row, expert])
            factor = factors[expert]
            staged[2i-1] = BFloat16((LifeAI._nvfp4_decode_e2m1(code & 0x0f) * scale) * factor)
            staged[2i] = BFloat16((LifeAI._nvfp4_decode_e2m1(code >> 4) * scale) * factor)
        end
        i += stride
    end
    return
end

function _inkling2_grouped_projection(
        experts::Union{LifeAI._Inkling2NVFP4Experts{<:CUDA.CuArray},
            LifeAI._Inkling2MXFP8Experts{<:CUDA.CuArray}}, x, active, counts,
    )
    _inkling2_cuda_packed(experts) || throw(ArgumentError("packed staging requires CUDA expert storage"))
    width, rows, _ = size(experts.packed)
    expanded_width = size(x, 1)
    ids = CUDA.CuArray(Int32.(active))
    staged = similar(x, BFloat16, expanded_width, rows, length(active))
    threads = 256
    blocks = min(cld(width * rows * length(active), threads), 65535)
    try
        CUDA.@cuda threads=threads blocks=blocks _inkling2_stage_active_kernel!(
            staged, experts.packed, experts.scales, _inkling2_packed_factors(experts), ids,
        )
        return _inkling2_grouped_bf16(staged, x, eachindex(active), counts)
    finally
        # Grouped GEMM and this release are ordered on the submitting stream.
        CUDA.unsafe_free!(staged)
    end
end
