const _INKLING2_WARP_MASK = UInt32(0xffffffff)

@inline function _inkling2_better_route(score, expert, best, best_expert)
    return (isnan(score) && !isnan(best)) || score > best ||
        ((score == best || (isnan(score) && isnan(best))) && expert < best_expert)
end

# One warp per token. Each lane scans its share of the expert scores, then
# the warp selects the next score with a stable expert-ID tie break.
function _inkling2_topk_kernel!(ids, weights, logits, bias, route_scale, ::Val{IDBase}=Val(1)) where {IDBase}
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
            @inbounds ids[rank, token] = zero_based + Int32(IDBase)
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
        scale = _inkling2_cuda_decode_e4m3(scales[block, row, expert])
        w_low = (_inkling2_cuda_decode_e2m1(code & 0x0f) * scale) * factor
        w_high = (_inkling2_cuda_decode_e2m1(code >> 4) * scale) * factor
        gate = muladd(low, w_low, gate)
        gate = muladd(high, w_high, gate)
        if Gated
            code_up = packed[i, row+1, expert]
            scale_up = _inkling2_cuda_decode_e4m3(scales[block, row+1, expert])
            u_low = (_inkling2_cuda_decode_e2m1(code_up & 0x0f) * scale_up) * factor
            u_high = (_inkling2_cuda_decode_e2m1(code_up >> 4) * scale_up) * factor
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
        w = _inkling2_cuda_decode_mxfp8(packed[i, row, expert], scales[block, row, expert])
        gate = muladd(x, w, gate)
        if Gated
            u = _inkling2_cuda_decode_mxfp8(packed[i, row+1, expert], scales[block, row+1, expert])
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

_inkling2_grouped_layer_supported(layer) =
    layer.router_bias isa CUDA.CuArray &&
    _inkling2_cuda_packed(layer.gate_up) && _inkling2_cuda_packed(layer.down)

struct _Inkling2RetainedProjection{A<:CUDA.CuArray{BFloat16,3}}
    weight::A
    populated::BitVector
end

mutable struct _Inkling2RetainedEntry
    # Zero leaves lifetime untracked on devices without stream-ordered allocation.
    remaining::Int
    projection::Union{Nothing,_Inkling2RetainedProjection}
end

struct _Inkling2GroupedArguments
    transa::Vector{CUDA.CUBLAS.cublasOperation_t}
    transb::Vector{CUDA.CUBLAS.cublasOperation_t}
    m::Vector{Cint}
    n::Vector{Cint}
    k::Vector{Cint}
    alpha::Vector{Float32}
    beta::Vector{Float32}
    group_sizes::Vector{Cint}
end

function _inkling2_grouped_arguments(groups, output, input)
    return _Inkling2GroupedArguments(
        fill(CUDA.CUBLAS.CUBLAS_OP_T, groups), fill(CUDA.CUBLAS.CUBLAS_OP_N, groups),
        fill(Cint(output), groups), Vector{Cint}(undef, groups), fill(Cint(input), groups),
        fill(1f0, groups), fill(0f0, groups), fill(Cint(1), groups),
    )
end

struct _Inkling2MoeSubmission{B}
    device_addresses::CUDA.CuArray{UInt,1,B}
    host_addresses::Vector{UInt}
    stage_ids::CUDA.CuArray{Int32,1,B}
    stage_host_ids::Vector{Int32}
    arguments::_Inkling2GroupedArguments
    host_ids::Matrix{Int32}
    cursor::Vector{Int}
    active::Vector{Int}
    counts::Vector{Int}
    token_ids::Vector{Int32}
end

mutable struct _Inkling2RoutedWorkspace{B}
    input_buffer::CUDA.CuArray{BFloat16,1,B}
    output_buffer::CUDA.CuArray{BFloat16,1,B}
    packed::CUDA.CuArray{BFloat16,2,B}
    activation::CUDA.CuArray{BFloat16,2,B}
    hidden::CUDA.CuArray{BFloat16,2,B}
    projected::CUDA.CuArray{BFloat16,2,B}
    logits::CUDA.CuArray{Float32,2,B}
    ids::CUDA.CuArray{Int32,2,B}
    factors::CUDA.CuArray{Float32,2,B}
    indices::CUDA.CuArray{Int32,1,B}
    submission::Union{Nothing,_Inkling2MoeSubmission{B}}
end

mutable struct _Inkling2RequestExperts
    model::LifeAI.Inkling2MiniModel
    retention_budget::Int
    retained_bytes::Int
    retained::IdDict{Any,_Inkling2RetainedEntry}
    oom_disabled::Bool
end

mutable struct _Inkling2PrefillWorkspace{B}
    buffer::CUDA.CuArray{BFloat16,1,B}
    retention_budget::Int
    retained_bytes::Int
    retained::IdDict{Any,_Inkling2RetainedEntry}
    routed::Union{Nothing,_Inkling2RoutedWorkspace{B}}
    request::Union{Nothing,_Inkling2RequestExperts}
end

_Inkling2PrefillWorkspace(buffer, budget::Int=0) =
    _Inkling2PrefillWorkspace(buffer, budget, 0, IdDict{Any,_Inkling2RetainedEntry}(), nothing, nothing)

_inkling2_routed_workspace!(::Nothing, x, c) = nothing

function _inkling2_routed_workspace!(workspace::_Inkling2PrefillWorkspace, x, c)
    workspace.routed === nothing || return workspace.routed
    width, tokens = size(x)
    intermediate = c.intermediate
    routes = tokens * c.top_k
    input_size = max(width, intermediate) * routes
    output_size = max(width, 2intermediate) * routes
    sizeof(BFloat16) * (input_size + output_size) <= (256 << 20) || return nothing

    created = CUDA.CuArray[]
    function own(array)
        push!(created, array)
        return array
    end
    try
        input = own(similar(x, BFloat16, input_size))
        output = own(similar(x, BFloat16, output_size))
        # Each arena has two non-overlapping uses on the same submitting stream.
        packed = own(_inkling2_buffer_view(input, (width, routes)))
        activation = own(_inkling2_buffer_view(output, (2intermediate, routes)))
        hidden = own(_inkling2_buffer_view(input, (intermediate, routes)))
        projected = own(_inkling2_buffer_view(output, (width, routes)))
        logits = own(similar(x, Float32, c.experts, tokens))
        ids = own(similar(x, Int32, c.top_k, tokens))
        factors = own(similar(x, Float32, c.top_k, tokens))
        indices = own(similar(x, Int32, routes))
        workspace.routed = _Inkling2RoutedWorkspace(
            input, output, packed, activation, hidden, projected, logits, ids, factors, indices, nothing,
        )
    catch error
        foreach(CUDA.unsafe_free!, Iterators.reverse(created))
        error isa CUDA.OutOfGPUMemoryError || rethrow()
        return nothing
    end
    return workspace.routed
end

_inkling2_moe_submission!(::Nothing, x, c) = nothing

function _inkling2_moe_submission!(routed::_Inkling2RoutedWorkspace, x, c)
    routed.submission === nothing || return routed.submission
    experts = c.experts
    addresses = stage_ids = nothing
    try
        addresses = similar(x, UInt, 3experts)
        stage_ids = similar(x, Int32, experts)
        tokens = size(x, 2)
        routed.submission = _Inkling2MoeSubmission(
            addresses, Vector{UInt}(undef, 3experts),
            stage_ids, Vector{Int32}(undef, experts),
            _inkling2_grouped_arguments(experts, 0, 0),
            Matrix{Int32}(undef, c.top_k, tokens), Vector{Int}(undef, experts),
            sizehint!(Int[], experts), sizehint!(Int[], experts), Vector{Int32}(undef, c.top_k*tokens),
        )
    catch error
        stage_ids === nothing || CUDA.unsafe_free!(stage_ids)
        addresses === nothing || CUDA.unsafe_free!(addresses)
        error isa CUDA.OutOfGPUMemoryError || rethrow()
        return nothing
    end
    return routed.submission
end

function _inkling2_release_routed_workspace!(workspace)
    routed = workspace.routed
    routed === nothing && return nothing
    if routed.submission !== nothing
        CUDA.unsafe_free!(routed.submission.device_addresses)
        CUDA.unsafe_free!(routed.submission.stage_ids)
        routed.submission = nothing
    end
    for array in (routed.packed, routed.activation, routed.hidden, routed.projected,
            routed.input_buffer, routed.output_buffer, routed.logits, routed.ids, routed.factors, routed.indices)
        CUDA.unsafe_free!(array)
    end
    workspace.routed = nothing
    return nothing
end

function _inkling2_retention_headroom()
    info = CUDA.CUDACore.MemoryInfo()
    live = something(info.pool_used_bytes, info.total_bytes - info.free_bytes)
    available = info.free_bytes + something(info.pool_reserved_bytes, live) - live
    limits = CUDA.CUDACore.memory_limits()
    for cap in (limits.soft, limits.hard)
        cap > 0 && (available = min(available, Int(min(cap, UInt(info.total_bytes))) - live))
    end
    return available
end

function _inkling2_retention_limit(available, retained, requested)
    # The retained buffers are already charged as live memory. Add them back
    # before splitting headroom between the cache and the rest of the decoder.
    target = clamp((available + retained - (8 << 30)) ÷ 2, 0, 20 << 30)
    return min(requested, max(retained, target))
end

_inkling2_retention_budget() = _inkling2_retention_limit(_inkling2_retention_headroom(), 0, 20 << 30)

function _inkling2_refresh_request_budget!(request, requested)
    request.oom_disabled && return nothing
    request.retention_budget = _inkling2_retention_limit(
        _inkling2_retention_headroom(), request.retained_bytes, requested)
    return nothing
end

function _inkling2_plan_retained_uses!(workspace, model)
    c = model.config.text
    for index in c.core_start+1:c.core_end
        layer = model.text.layers[index]
        _inkling2_grouped_layer_supported(layer) || continue
        for experts in (layer.gate_up, layer.down)
            haskey(workspace.retained, experts) ||
                (workspace.retained[experts] = _Inkling2RetainedEntry(0, nothing))
        end
    end
    workspace.request === nothing && CUDA.CUDACore.stream_ordered(CUDA.device()) || return nothing
    # Count every use of a core projection, including tied prefix or suffix
    # layers and the case where a layer uses the same handle twice.
    for (index, layer) in enumerate(model.text.layers)
        _inkling2_grouped_layer_supported(layer) || continue
        visits = c.core_start < index <= c.core_end ? c.passes : 1
        for experts in (layer.gate_up, layer.down)
            entry = get(workspace.retained, experts, nothing)
            entry === nothing || (entry.remaining += visits)
        end
    end
    return nothing
end

_inkling2_prefill_workspace_supported(model, tokens) =
    model.text.expert_backend in (:packed, :native) && tokens >= 16 &&
    model.config.text.experts <= 1024 && _inkling2_grouped_supported()

function LifeAI._inkling2_prefill_workspace(model, x::CUDA.CuMatrix{Float32})
    tokens = size(x, 2)
    _inkling2_prefill_workspace_supported(model, tokens) || return nothing
    budget = model.config.text.passes > 1 && 256 <= tokens <= LifeAI._INKLING2_PREFILL_CHUNK ?
        _inkling2_retention_budget() : 0
    workspace = _Inkling2PrefillWorkspace(similar(x, BFloat16, 0), budget)
    budget > 0 && _inkling2_plan_retained_uses!(workspace, model)
    return workspace
end

function LifeAI._inkling2_forward_prefill_workspace(cache::LifeAI.Inkling2MiniCache,
        x::CUDA.CuMatrix{Float32})
    model = cache.model
    if model.text.expert_backend === :native && _inkling2_native_tokens(size(x,2))
        cache.prefill_experts === nothing || LifeAI._inkling2_clear_prefill_experts!(cache)
        return _inkling2_native_workspace(model, x)
    end
    requested = cache.prefill_expert_cache_bytes
    request = cache.prefill_experts
    if requested <= 0
        request === nothing || LifeAI._inkling2_clear_prefill_experts!(cache)
        return LifeAI._inkling2_prefill_workspace(model, x)
    end
    if request !== nothing && (request.model !== model || request.retained_bytes > requested)
        LifeAI._inkling2_clear_prefill_experts!(cache)
        request = nothing
    end
    tokens = size(x, 2)
    _inkling2_prefill_workspace_supported(model, tokens) || return nothing
    if tokens > LifeAI._INKLING2_PREFILL_CHUNK || model.config.text.passes <= 1
        return LifeAI._inkling2_prefill_workspace(model, x)
    end
    if request === nothing
        request = _Inkling2RequestExperts(model, 0, 0, IdDict{Any,_Inkling2RetainedEntry}(), false)
        cache.prefill_experts = request
    end
    _inkling2_refresh_request_budget!(request, requested)
    workspace = _Inkling2PrefillWorkspace(similar(x, BFloat16, 0), request.retention_budget,
        request.retained_bytes, request.retained, nothing, request)
    if workspace.retention_budget > 0 && isempty(workspace.retained)
        _inkling2_plan_retained_uses!(workspace, model)
    end
    return workspace
end

function _inkling2_drop_retained!(workspace)
    for entry in values(workspace.retained)
        entry.projection === nothing || CUDA.unsafe_free!(entry.projection.weight)
    end
    empty!(workspace.retained)
    workspace.retained_bytes = 0
    return nothing
end

LifeAI._inkling2_release_request_experts!(request::_Inkling2RequestExperts) =
    _inkling2_drop_retained!(request)

function LifeAI._inkling2_failed_prefill_experts!(request::_Inkling2RequestExperts, error)
    retry = error isa CUDA.OutOfGPUMemoryError && request.retention_budget > 0
    _inkling2_drop_retained!(request)
    if retry
        request.retention_budget = 0
        request.oom_disabled = true
    end
    return retry
end

function _inkling2_finish_retained_use!(workspace, experts)
    entry = get(workspace.retained, experts, nothing)
    (entry === nothing || entry.remaining == 0) && return nothing
    entry.remaining -= 1
    entry.remaining > 0 && return nothing
    delete!(workspace.retained, experts)
    if entry.projection !== nothing
        weight = entry.projection.weight
        bytes = sizeof(BFloat16) * length(weight)
        # This is the same stream that just submitted the final grouped GEMM.
        CUDA.unsafe_free!(weight)
        workspace.retained_bytes -= bytes
    end
    return nothing
end

function LifeAI._inkling2_release_prefill_workspace!(workspace::_Inkling2PrefillWorkspace)
    if workspace.request === nothing
        _inkling2_drop_retained!(workspace)
    else
        workspace.request.retained_bytes = workspace.retained_bytes
    end
    try
        _inkling2_release_routed_workspace!(workspace)
    finally
        CUDA.unsafe_free!(workspace.buffer)
    end
    return nothing
end

function LifeAI._inkling2_decoder(model, visits, past, limit, x, workspace::_Inkling2PrefillWorkspace)
    signature = Tuple{Any,Any,Any,Any,Any,Any}
    try
        return invoke(LifeAI._inkling2_decoder, signature, model, visits, past, limit, x, workspace)
    catch error
        error isa CUDA.OutOfGPUMemoryError && workspace.retention_budget > 0 &&
            workspace.request === nothing || rethrow()
        _inkling2_drop_retained!(workspace)
        workspace.retention_budget = 0
        # Only successful forwards publish visits and position. A retry writes
        # the same uncommitted KV ranges after dropping retained projections.
        return invoke(LifeAI._inkling2_decoder, signature, model, visits, past, limit, x, workspace)
    end
end

function LifeAI._inkling2_moe(model, layer, x::CUDA.CuArray{Float32,2}, shifts, workspace=nothing)
    if model.config.text.experts <= 1024 && _inkling2_grouped_layer_supported(layer)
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
@inline function _inkling2_cuda_decode_e2m1(code)
    bits = UInt32(code)
    exponent = (bits >> 1) & UInt32(3)
    fraction = bits & UInt32(1)
    magnitude = iszero(exponent) ? fraction * UInt32(0x3f000000) :
        ((exponent + UInt32(126)) << 23) | (fraction << 22)
    return reinterpret(Float32, magnitude | ((bits & UInt32(8)) << 28))
end

@inline function _inkling2_cuda_decode_e4m3(code)
    bits = UInt32(code)
    exponent = bits >> 3
    fraction = bits & UInt32(7)
    return iszero(exponent) ? Float32(fraction) * 0.001953125f0 :
        reinterpret(Float32, ((exponent + UInt32(120)) << 23) | (fraction << 20))
end

@inline function _inkling2_cuda_decode_mxfp8(code, scale)
    magnitude = code & 0x7f
    magnitude == 0x7f && return NaN32
    value = _inkling2_cuda_decode_e4m3(magnitude) * scale
    return iszero(code & 0x80) ? value : -value
end

@inline _inkling2_cuda_decode_mxfp8(code, scale::UInt8) =
    _inkling2_cuda_decode_mxfp8(code, exp2(Float32(scale) - 127f0))

@inline function _inkling2_stage_pair(low, high)
    a = UInt32(reinterpret(UInt16, BFloat16(low)))
    b = UInt32(reinterpret(UInt16, BFloat16(high)))
    return a | (b << 16)
end

function _inkling2_stage_active_kernel!(staged, packed, scales, factors, active, ::Val{Physical}) where {Physical}
    group = CUDA.blockIdx().y
    @inbounds expert = active[group]
    output_pairs = reinterpret(UInt32, staged)
    input_pairs = factors === nothing ? reinterpret(UInt16, packed) : packed
    items = size(input_pairs, 1) * size(input_pairs, 2)
    scale_count = size(scales, 1) * size(scales, 2)
    source = items * (expert - 1)
    destination = items * ((Physical ? expert : group) - 1)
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
            low = _inkling2_cuda_decode_mxfp8(UInt8(code & 0xff), scale)
            high = _inkling2_cuda_decode_mxfp8(UInt8(code >> 8), scale)
        else
            scale = _inkling2_cuda_decode_e4m3(scales[scale_base + ((offset - 1) >> 3) + 1])
            low = (_inkling2_cuda_decode_e2m1(code & 0x0f) * scale) * factor
            high = (_inkling2_cuda_decode_e2m1(code >> 4) * scale) * factor
        end
        output_pairs[destination + offset] = _inkling2_stage_pair(low, high)
        offset += stride
    end
    return nothing
end

const _Inkling2BFloat16x8 = NTuple{4,VecElement{UInt32}}

@inline function _inkling2_stage_four_pairs(word, scale, factor)
    return ntuple(Val(4)) do index
        byte = (word >> ((index - 1) * 8)) & UInt32(0xff)
        low = (_inkling2_cuda_decode_e2m1(byte & UInt32(0x0f)) * scale) * factor
        high = (_inkling2_cuda_decode_e2m1(byte >> 4) * scale) * factor
        VecElement(_inkling2_stage_pair(low, high))
    end
end

# Each lane reads one NVFP4 scale block and writes its sixteen BF16 values.
function _inkling2_stage_nvfp4_kernel!(staged, packed, scales, factors, active, ::Val{Physical}) where {Physical}
    group = CUDA.blockIdx().y
    @inbounds expert = active[group]
    words = reinterpret(UInt64, packed)
    vectors = reinterpret(Core.LLVMPtr{_Inkling2BFloat16x8,CUDA.AS.Global}, pointer(staged))
    items = size(words, 1) * size(words, 2)
    source = items * (expert - 1)
    destination = items * ((Physical ? expert : group) - 1)
    @inbounds factor = factors[expert]
    offset = (CUDA.blockIdx().x - Int32(1)) * CUDA.blockDim().x + CUDA.threadIdx().x
    stride = CUDA.blockDim().x * CUDA.gridDim().x
    @inbounds while offset <= items
        word = words[source + offset]
        scale = _inkling2_cuda_decode_e4m3(scales[source + offset])
        # The two stores cover one scale block in the original nibble order.
        vector = 2 * (destination + offset)
        unsafe_store!(vectors, _inkling2_stage_four_pairs(word % UInt32, scale, factor), vector - 1, Val(16))
        unsafe_store!(vectors, _inkling2_stage_four_pairs((word >> 32) % UInt32, scale, factor), vector, Val(16))
        offset += stride
    end
    return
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

function _inkling2_stage_dimensions(experts, x, active)
    _inkling2_cuda_packed(experts) || throw(ArgumentError("packed staging requires CUDA expert storage"))
    width, rows, count = size(experts.packed)
    factors = _inkling2_packed_factors(experts)
    block_width = factors === nothing ? 32 : 8
    expanded_width = factors === nothing ? width : 2width
    size(x, 1) == expanded_width || throw(DimensionMismatch("Inkling 2 expert input width mismatch"))
    width % block_width == 0 && size(experts.scales) == (width ÷ block_width, rows, count) ||
        throw(DimensionMismatch("Inkling 2 expert scale blocks do not match the input width"))
    all(expert -> 1 <= expert <= count, active) || throw(ArgumentError("Inkling 2 expert ID out of range"))
    return (expanded_width, rows, count), factors
end

function _inkling2_stage_write!(staged, experts, active, factors, physical, submission=nothing)
    groups = length(active)
    groups == 0 && return nothing
    reuse_ids = submission !== nothing && groups <= length(submission.stage_ids)
    ids = if reuse_ids
        for (index, expert) in enumerate(active)
            submission.stage_host_ids[index] = expert
        end
        copyto!(submission.stage_ids, 1, submission.stage_host_ids, 1, groups)
    else
        CUDA.CuArray(collect(Int32, active))
    end
    try
        threads = 256
        # Enough blocks to cover the GPU even when few experts receive tokens.
        width, rows, _ = size(experts.packed)
        items = (factors === nothing ? width ÷ 2 : width) * rows
        vectorized = factors !== nothing && UInt(pointer(experts.packed)) % 8 == 0 && UInt(pointer(staged)) % 16 == 0
        blocks = (min(cld(vectorized ? items ÷ 8 : items, threads), cld(8192, groups)), groups)
        if vectorized
            CUDA.@cuda threads=threads blocks=blocks _inkling2_stage_nvfp4_kernel!(
                staged, experts.packed, experts.scales, factors, ids, physical,
            )
        else
            CUDA.@cuda threads=threads blocks=blocks _inkling2_stage_active_kernel!(
                staged, experts.packed, experts.scales, factors, ids, physical,
            )
        end
    finally
        reuse_ids || CUDA.unsafe_free!(ids)
    end
    return nothing
end

function _inkling2_stage_storage(experts, x, active, workspace, submission=nothing)
    (input, output, count), factors = _inkling2_stage_dimensions(experts, x, active)
    dims = (input, output, length(active))
    staged = _inkling2_staging_buffer(x, dims, workspace, input * output * count)
    try
        _inkling2_stage_write!(staged, experts, active, factors, Val(false), submission)
        return staged, dims
    catch
        workspace === nothing && CUDA.unsafe_free!(staged)
        rethrow()
    end
end

function _inkling2_retained_stage!(workspace, experts, x, active, submission=nothing)
    entry = get(workspace.retained, experts, nothing)
    (entry === nothing || isempty(active)) && return nothing
    projection = entry.projection
    # A new buffer on its final use cannot pay off. An existing buffer may
    # still need to expand the experts that have just become active.
    projection === nothing && entry.remaining == 1 && return nothing
    dims, factors = _inkling2_stage_dimensions(experts, x, active)
    if projection === nothing
        bytes = sizeof(BFloat16) * prod(dims)
        bytes <= workspace.retention_budget - workspace.retained_bytes || return nothing
        populated = falses(dims[3])
        projection = _Inkling2RetainedProjection(similar(x, BFloat16, dims), populated)
        entry.projection = projection
        workspace.retained_bytes += bytes
    end
    missing_experts = unique!(Int[expert for expert in active if !projection.populated[expert]])
    if !isempty(missing_experts)
        _inkling2_stage_write!(projection.weight, experts, missing_experts, factors, Val(true), submission)
        projection.populated[missing_experts] .= true
    end
    return projection.weight
end

function _inkling2_buffer_view(buffer, dims)
    required = prod(dims)
    length(buffer) == required && return reshape(buffer, dims)
    prefix = view(buffer, 1:required)
    try
        return reshape(prefix, dims)
    finally
        CUDA.unsafe_free!(prefix)
    end
end

function _inkling2_stage_active(experts, x, active, workspace=nothing)
    staged, dims = _inkling2_stage_storage(experts, x, active, workspace)
    return workspace === nothing ? staged : _inkling2_buffer_view(staged, dims)
end

function _inkling2_grouped_projection(
        experts::Union{LifeAI._Inkling2NVFP4Experts{<:CUDA.CuArray},
            LifeAI._Inkling2MXFP8Experts{<:CUDA.CuArray}}, x, active, counts, workspace=nothing, destination=nothing, submission=nothing,
    )
    if workspace !== nothing
        retained = _inkling2_retained_stage!(workspace, experts, x, active, submission)
        if retained !== nothing
            y = _inkling2_grouped_bf16(retained, x, active, counts; destination, submission)
            _inkling2_finish_retained_use!(workspace, experts)
            return y
        end
    end
    staged, dims = _inkling2_stage_storage(experts, x, active, workspace, submission)
    y = try
        # Both the expansion and GEMM use the submitting stream. The GEMM
        # only needs the staging address and matrix dimensions.
        _inkling2_grouped_bf16(staged, x, eachindex(active), counts, dims[1], dims[2]; destination, submission)
    finally
        workspace === nothing && CUDA.unsafe_free!(staged)
    end
    workspace === nothing || _inkling2_finish_retained_use!(workspace, experts)
    return y
end
