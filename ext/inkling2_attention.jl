using LinearAlgebra: mul!

# KV views retain the backing buffer's stride between heads. Pass that stride
# to cuBLAS so attention can use the active tokens without packing the cache.
const _Inkling2CuKVView = SubArray{Float32,3,<:CUDA.CuArray{Float32,3},
    <:Tuple{Base.Slice,UnitRange{Int},Base.Slice}}

LifeAI._inkling2_key_scores(k::_Inkling2CuKVView, q::CUDA.CuArray{Float32,3}) =
    CUDA.CUBLAS.gemm_strided_batched('T', 'N', k, q)

LifeAI._inkling2_value_context(v::_Inkling2CuKVView, p::CUDA.CuArray{Float32,3}) =
    CUDA.CUBLAS.gemm_strided_batched('N', 'N', v, p)

# Inkling's grouped scores already contain the QK dot products. Apply the
# relative-position bias, causal mask and learned sink in one softmax pass.
@inline function _inkling2_reduce_block(value, warp_reduce, identity)
    thread = CUDA.threadIdx().x
    warp = (thread - 1) ÷ 32 + 1
    lane = (thread - 1) % 32 + 1
    shared = CUDA.CuStaticSharedArray(Float32, 9)
    value = warp_reduce(value)
    lane == 1 && (@inbounds shared[warp] = value)
    CUDA.sync_threads()
    if warp == 1
        @inbounds partial = lane <= CUDA.blockDim().x ÷ 32 ? shared[lane] : identity
        result = warp_reduce(partial)
        lane == 1 && (@inbounds shared[9] = result)
    end
    CUDA.sync_threads()
    return @inbounds shared[9]
end

function _inkling2_attention_softmax_kernel!(dots, bias, sink, window, scale, tokens)
    thread = CUDA.threadIdx().x
    stride = CUDA.blockDim().x
    column = CUDA.blockIdx().x
    keys = size(dots, 1)
    query_position = keys - tokens + (column - 1) % tokens + 1
    extent = size(bias, 1)
    offset = keys * (column - 1)
    @inbounds sink_value = sink[column]

    maximum_score = sink_value
    key = thread
    while key <= keys
        distance = query_position - key
        allowed = distance >= 0 && (window == 0 || distance < window)
        @inbounds position_bias = 0 <= distance < extent ? bias[distance+1,column] : 0f0
        @inbounds score = allowed ? dots[offset+key] * scale + position_bias : -Inf32
        @inbounds dots[offset+key] = score
        maximum_score = max(maximum_score, score)
        key += stride
    end
    maximum_score = _inkling2_reduce_block(maximum_score, _flint_long_warp_max, -Inf32)

    total = 0f0
    key = thread
    while key <= keys
        @inbounds numerator = exp(dots[offset+key] - maximum_score)
        @inbounds dots[offset+key] = numerator
        total += numerator
        key += stride
    end
    total = _inkling2_reduce_block(total, _flint_long_warp_sum, 0f0)
    denominator = total + exp(sink_value - maximum_score)
    key = thread
    while key <= keys
        @inbounds dots[offset+key] /= denominator
        key += stride
    end
    return
end

_inkling2_reduction_threads(rows) = clamp(nextpow(2, rows), 32, 256)

function _inkling2_attention_softmax!(dots, bias, sink, window, scale, tokens)
    keys, columns, batches = size(dots)
    CUDA.@cuda threads=_inkling2_reduction_threads(keys) blocks=(columns * batches) _inkling2_attention_softmax_kernel!(
        dots, bias, sink, Int32(window), scale, tokens)
    return dots
end

LifeAI._inkling2_attention_probabilities!(dots::CUDA.CuArray{Float32,3}, bias, sink, window, _to, scale) =
    _inkling2_attention_softmax!(dots, bias, sink, window, scale, size(dots, 2))

mutable struct _Inkling2AttentionBuffer{N,B}
    owner::Union{Nothing,CUDA.CuArray{Float32,1,B}}
    array::Union{Nothing,CUDA.CuArray{Float32,N,B}}
end

struct _Inkling2AttentionWorkspace{B}
    scores::_Inkling2AttentionBuffer{3,B}
    bias::_Inkling2AttentionBuffer{2,B}
end

function LifeAI._inkling2_attention_workspace(x::CUDA.CuArray{Float32,2,B}) where {B}
    size(x, 2) > 1 || return nothing
    return _Inkling2AttentionWorkspace(_Inkling2AttentionBuffer{3,B}(nothing, nothing),
        _Inkling2AttentionBuffer{2,B}(nothing, nothing))
end

function _inkling2_attention_array!(buffer, prototype, dims)
    current = buffer.array
    current !== nothing && size(current) == dims && return current
    current === nothing || CUDA.unsafe_free!(current)
    buffer.array = nothing
    required = prod(dims)
    owner = buffer.owner
    if owner === nothing || length(owner) < required
        owner === nothing || CUDA.unsafe_free!(owner)
        buffer.owner = nothing
        owner = similar(prototype, Float32, required)
        buffer.owner = owner
    end
    if length(owner) == required
        buffer.array = reshape(owner, dims)
    else
        prefix = view(owner, 1:required)
        try
            buffer.array = reshape(prefix, dims)
        finally
            CUDA.unsafe_free!(prefix)
        end
    end
    return buffer.array
end

function LifeAI._inkling2_release_attention_workspace!(workspace::_Inkling2AttentionWorkspace)
    for buffer in (workspace.scores, workspace.bias)
        buffer.array === nothing || CUDA.unsafe_free!(buffer.array)
        buffer.owner === nothing || CUDA.unsafe_free!(buffer.owner)
        buffer.array = nothing
        buffer.owner = nothing
    end
    return nothing
end

function LifeAI._inkling2_attention_context(
        k::Union{CUDA.CuArray{Float32,3},_Inkling2CuKVView}, v,
        q::CUDA.CuArray{Float32,3,B}, rel_proj::CUDA.CuMatrix{Float32},
        rel::CUDA.CuMatrix{Float32}, sink, tokens, heads, window, to, scale,
        workspace::_Inkling2AttentionWorkspace{B},
    ) where {B}
    # Both outputs are tightly packed. Changing the active KV length only
    # changes the logical prefix of the score buffer.
    score_dims = (size(k, 2), size(q, 2), size(q, 3))
    bias_dims = (size(rel_proj, 1), size(rel, 2))
    # Leave unusually large attention tensors scoped to their own visit.
    if sizeof(Float32) * (prod(score_dims) + prod(bias_dims)) > 512 << 20
        return LifeAI._inkling2_attention_context(k, v, q, rel_proj, rel, sink, tokens, heads, window, to, scale, nothing)
    end
    dots = _inkling2_attention_array!(workspace.scores, q, score_dims)
    bias = _inkling2_attention_array!(workspace.bias, q, bias_dims)
    if k isa _Inkling2CuKVView
        CUDA.CUBLAS.gemm_strided_batched!('T', 'N', 1f0, k, q, 0f0, dots)
    else
        LifeAI.NNlib.batched_mul!(dots, LifeAI.NNlib.batched_transpose(k), q, 1f0, 0f0)
    end
    mul!(bias, rel_proj, rel)
    _inkling2_attention_softmax!(dots, bias, sink, window, scale, tokens)
    # The next layer only overwrites dots after this same-stream GEMM.
    return LifeAI._inkling2_value_context(v, dots)
end

const _Inkling2MixView = SubArray{Float32,2,<:CUDA.CuArray{Float32,3},
    <:Tuple{Base.Slice,Int,Base.Slice}}
const _Inkling2MixInput = Union{CUDA.CuMatrix{Float32},_Inkling2MixView}

function _inkling2_cuda_mix_member(result, index)
    size(result, 3) == 1 && return LifeAI._inkling2_mix_member(result, index)
    return view(result, :, index, :)
end

LifeAI._inkling2_loop_message_member(result::CUDA.CuArray{Float32,3}, index) =
    _inkling2_cuda_mix_member(result, index)

LifeAI._inkling2_layer_mix_member(result::CUDA.CuArray{Float32,3}, index) =
    _inkling2_cuda_mix_member(result, index)

_inkling2_mix_source(input::CUDA.CuMatrix) = (input, nothing)
_inkling2_mix_source(input::_Inkling2MixView) = (parent(input), parentindices(input)[2])

@inline _inkling2_mix_offset(input, ::Nothing, token, rows) = token * rows
@inline _inkling2_mix_offset(input, index, token, rows) =
    (token * size(input, 2) + index - 1) * rows

@inline _inkling2_norm_weight(weight::Float32, index) = weight
@inline _inkling2_norm_weight(weight, index) = @inbounds weight[(index - 1) % length(weight) + 1]

@inline _inkling2_norm_input(::Val{:rms}, value, weight, index) = value
@inline _inkling2_norm_input(::Val{:clip}, value, weight, index) = value * _inkling2_norm_weight(weight, index)
@inline _inkling2_norm_output(::Val{:rms}, value, factor, weight, index) =
    (value * factor) * _inkling2_norm_weight(weight, index)
@inline _inkling2_norm_output(::Val{:clip}, value, factor, weight, index) = value * factor

@inline _inkling2_norm_factor(::Val{:rms}, sum_squares, rows, eps) =
    inv(sqrt(sum_squares / Float32(rows) + eps))
@inline _inkling2_norm_factor(::Val{:clip}, sum_squares, rows, threshold) =
    min(1f0, threshold / (sqrt(sum_squares) + 1f-6))

@inline _inkling2_apply_token_scale(value, ::Nothing) = value
@inline _inkling2_apply_token_scale(value, scale) = value * scale

@inline function _inkling2_normalize_column!(
        output, output_offset, input, input_offset, weight, parameter, mode,
        rows=size(input, 1), weight_offset=input_offset, token_scale=nothing,
    )
    thread = CUDA.threadIdx().x
    stride = CUDA.blockDim().x
    sum_squares = 0f0
    row = thread
    while row <= rows
        index = input_offset + row
        @inbounds value = _inkling2_norm_input(mode, input[index], weight, weight_offset+row)
        sum_squares += value * value
        row += stride
    end
    sum_squares = _inkling2_reduce_block(sum_squares, _flint_long_warp_sum, 0f0)
    factor = _inkling2_norm_factor(mode, sum_squares, rows, parameter)
    row = thread
    while row <= rows
        index = input_offset + row
        @inbounds value = _inkling2_norm_input(mode, input[index], weight, weight_offset+row)
        normalized = _inkling2_norm_output(mode, value, factor, weight, weight_offset+row)
        @inbounds output[output_offset+row] = _inkling2_apply_token_scale(normalized, token_scale)
        row += stride
    end
    return
end

function _inkling2_normalize_kernel!(output, input, index, weight, parameter, mode)
    token = CUDA.blockIdx().x - 1
    rows = size(output, 1)
    offset = token * rows
    input_offset = _inkling2_mix_offset(input, index, token, rows)
    _inkling2_normalize_column!(output, offset, input, input_offset, weight, parameter, mode, rows, offset)
    return
end

_inkling2_normalize(input, weight, parameter, mode) =
    _inkling2_normalize!(similar(input), input, nothing, weight, parameter, mode)

function _inkling2_normalize(input::_Inkling2MixView, weight, parameter, mode)
    source, index = _inkling2_mix_source(input)
    return _inkling2_normalize!(similar(source, size(input)), source, index, weight, parameter, mode)
end

function _inkling2_normalize!(output, input, index, weight, parameter, mode)
    isempty(output) && return output
    rows = size(output, 1)
    CUDA.@cuda threads=_inkling2_reduction_threads(rows) blocks=(length(output) ÷ rows) _inkling2_normalize_kernel!(
        output, input, index, weight, Float32(parameter), mode)
    return output
end

function _inkling2_prepare_mix_kernel!(output, inputs)
    column = CUDA.blockIdx().x - 1
    token, member = divrem(column, length(inputs))
    input = @inbounds inputs[member+1]
    rows = size(output, 1)
    _inkling2_normalize_column!(output, column * rows, input, token * rows, 1f0, 1f-6, Val(:rms))
    return
end

function LifeAI._inkling2_prepare_mix(blocks::AbstractVector{<:CUDA.CuArray{Float32,2}},
        partial::CUDA.CuArray{Float32,2})
    # Bound the by-value kernel arguments for custom configurations.
    if isempty(partial) || length(blocks) >= 32 || !all(block -> size(block) == size(partial), blocks)
        return invoke(LifeAI._inkling2_prepare_mix, Tuple{Any,Any}, blocks, partial)
    end
    inputs = (blocks..., partial)
    rows, tokens = size(partial)
    output = similar(partial, rows, length(inputs), tokens)
    # Each CTA keeps the original column reduction and writes one dense output column.
    CUDA.@cuda threads=_inkling2_reduction_threads(rows) blocks=(tokens * length(inputs)) _inkling2_prepare_mix_kernel!(
        output, inputs)
    return output
end

mutable struct _Inkling2MixWorkspace{B}
    blocks::Union{Nothing,Vector{CUDA.CuArray{Float32,2,B}}}
    stack::Union{Nothing,CUDA.CuArray{Float32,3,B}}
    flat::Union{Nothing,CUDA.CuArray{Float32,2,B}}
end

function LifeAI._inkling2_mix_workspace(x::CUDA.CuArray{Float32,2,B}) where {B}
    size(x, 2) > 1 || return nothing
    return _Inkling2MixWorkspace{B}(nothing, nothing, nothing)
end

function LifeAI._inkling2_release_mix_workspace!(workspace::_Inkling2MixWorkspace)
    workspace.flat === nothing || CUDA.unsafe_free!(workspace.flat)
    workspace.stack === nothing || CUDA.unsafe_free!(workspace.stack)
    workspace.blocks = nothing
    workspace.stack = nothing
    workspace.flat = nothing
    return nothing
end

function _inkling2_update_mix_partial_kernel!(stack, partial)
    token = CUDA.blockIdx().x - 1
    rows, count, _ = size(stack)
    destination = (token * count + count - 1) * rows
    _inkling2_normalize_column!(stack, destination, partial, token * rows, 1f0, 1f-6, Val(:rms))
    return
end

function LifeAI._inkling2_mix(blocks::Vector{CUDA.CuArray{Float32,2,B}},
        partial::CUDA.CuArray{Float32,2,B}, queries, workspace::_Inkling2MixWorkspace{B};
        select_member=LifeAI._inkling2_mix_member) where {B}
    rows, tokens = size(partial)
    if workspace.blocks === blocks && size(workspace.stack) == (rows, length(blocks) + 1, tokens)
        # The previous mix's GEMMs were submitted on this stream before we
        # overwrite its partial column. The completed residual blocks are immutable.
        CUDA.@cuda threads=_inkling2_reduction_threads(rows) blocks=tokens _inkling2_update_mix_partial_kernel!(
            workspace.stack, partial)
    else
        if isempty(blocks) || isempty(partial) || !all(block -> size(block) == size(partial), blocks)
            return LifeAI._inkling2_mix(blocks, partial, queries; select_member)
        end
        LifeAI._inkling2_release_mix_workspace!(workspace)
        workspace.stack = LifeAI._inkling2_prepare_mix(blocks, partial)
        workspace.flat = reshape(workspace.stack, rows, :)
        workspace.blocks = blocks
    end
    return LifeAI._inkling2_mix_prepared(workspace.stack, queries, workspace.flat; select_member)
end

function _inkling2_gate_input_kernel!(output, hidden, hidden_index, message, message_index, eps, hidden_normalized)
    column = CUDA.blockIdx().x - 1
    token, member = divrem(column, 2)
    rows = size(hidden, 1)
    output_offset = column * rows
    if member == 1
        message_offset = _inkling2_mix_offset(message, message_index, token, rows)
        _inkling2_normalize_column!(output, output_offset, message, message_offset, 1f0, eps, Val(:rms), rows)
    else
        hidden_offset = _inkling2_mix_offset(hidden, hidden_index, token, rows)
        if hidden_normalized
            # Sliding attention can reuse one normalized hidden state across three gates.
            row = CUDA.threadIdx().x
            while row <= rows
                @inbounds output[output_offset+row] = hidden[hidden_offset+row]
                row += CUDA.blockDim().x
            end
        else
            _inkling2_normalize_column!(output, output_offset, hidden, hidden_offset, 1f0, eps, Val(:rms), rows)
        end
    end
    return
end

function LifeAI._inkling2_gate_input(hidden::_Inkling2MixInput, message::_Inkling2MixInput,
        eps, normalized_hidden::Union{Nothing,CUDA.CuMatrix{Float32}})
    left = normalized_hidden === nothing ? hidden : normalized_hidden
    if isempty(left) || size(left) != size(message)
        return invoke(LifeAI._inkling2_gate_input, Tuple{Any,Any,Any,Any},
            hidden, message, eps, normalized_hidden)
    end
    rows, tokens = size(left)
    hidden_source, hidden_index = _inkling2_mix_source(left)
    message_source, message_index = _inkling2_mix_source(message)
    # The controller GEMM reads dense columns even when either source is strided.
    output = similar(hidden_source, 2rows, tokens)
    CUDA.@cuda threads=_inkling2_reduction_threads(rows) blocks=(2tokens) _inkling2_gate_input_kernel!(
        output, hidden_source, hidden_index, message_source, message_index,
        Float32(eps), normalized_hidden !== nothing)
    return output
end

const _Inkling2NormalizationWeight = Union{Float32,CUDA.CuArray{Float32}}

LifeAI._inkling2_rms(input::CUDA.CuArray{Float32}, eps, weight::_Inkling2NormalizationWeight=1f0) =
    _inkling2_normalize(input, weight, eps, Val(:rms))

LifeAI._inkling2_rms(input::_Inkling2MixView, eps, weight::_Inkling2NormalizationWeight=1f0) =
    _inkling2_normalize(input, weight, eps, Val(:rms))

function LifeAI._inkling2_rms(input::_Inkling2MixView, eps, weight)
    source, index = _inkling2_mix_source(input)
    return LifeAI._inkling2_rms(LifeAI._inkling2_mix_member(source, index), eps, weight)
end

LifeAI._inkling2_clip(input::CUDA.CuArray{Float32}, threshold, weight::_Inkling2NormalizationWeight=1f0) =
    _inkling2_normalize(input, weight, threshold, Val(:clip))

@inline _inkling2_projection_scale(::Nothing, token) = nothing
@inline _inkling2_projection_scale(tau, token) = @inbounds tau[token]

function _inkling2_projected_clip_kernel!(output, projected, first_row, weight, threshold, tau)
    rows, tokens, heads = size(output)
    column = CUDA.blockIdx().x - 1
    head, token = divrem(column, tokens)
    input_offset = token * size(projected, 1) + first_row + head * rows
    weight_offset = (token * heads + head) * rows
    _inkling2_normalize_column!(output, column * rows, projected, input_offset, weight, threshold,
        Val(:clip), rows, weight_offset, _inkling2_projection_scale(tau, token+1))
    return
end

function _inkling2_projected_clip(projected, first_row, rows, heads, weight, threshold, tau)
    tokens = size(projected, 2)
    output = similar(projected, rows, tokens, heads)
    CUDA.@cuda threads=_inkling2_reduction_threads(rows) blocks=(tokens * heads) _inkling2_projected_clip_kernel!(
        output, projected, first_row, weight, Float32(threshold), tau)
    return output
end

function LifeAI._inkling2_projected_q_rel(projected::CUDA.CuMatrix{Float32}, attn, c, d, heads, tau)
    tokens = size(projected, 2)
    if tokens <= 1 || !(attn.l2q isa _Inkling2NormalizationWeight &&
            attn.l2rel isa _Inkling2NormalizationWeight &&
            (tau === nothing || (tau isa CUDA.CuVector{Float32} && length(tau) == tokens)))
        return invoke(LifeAI._inkling2_projected_q_rel, Tuple{Any,Any,Any,Any,Any,Any},
            projected, attn, c, d, heads, tau)
    end
    q = _inkling2_projected_clip(projected, 0, d, heads, attn.l2q, c.qk_clip, tau)
    rel = _inkling2_projected_clip(projected, d * heads, c.relative_dim, heads, attn.l2rel, c.relative_clip, tau)
    return q, rel
end

function _inkling2_attention_output_kernel!(out, context, projected, gate_offset, d, tokens)
    index = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    if index <= length(out)
        token, feature = divrem(index - 1, size(out, 1))
        head, row = divrem(feature, d)
        @inbounds gate = LifeAI._inkling2_sigmoid(projected[gate_offset+feature+1, token+1])
        @inbounds out[index] = context[(head*tokens+token)*d+row+1] * gate
    end
    return
end

function LifeAI._inkling2_projected_attention_output(
        context::CUDA.CuArray{Float32,3}, projected::CUDA.CuMatrix{Float32},
        gate_rows::UnitRange{Int}, d, heads,
    )
    tokens = size(projected, 2)
    if tokens <= 1
        return invoke(LifeAI._inkling2_projected_attention_output, Tuple{Any,Any,Any,Any,Any},
            context, projected, gate_rows, d, heads)
    end
    out = similar(projected, d * heads, tokens)
    CUDA.@cuda threads=256 blocks=cld(length(out), 256) _inkling2_attention_output_kernel!(
        out, context, projected, first(gate_rows)-1, d, tokens)
    return out
end

const _Inkling2CuProjectionRows = SubArray{Float32,2,<:CUDA.CuMatrix{Float32},
    <:Tuple{UnitRange{Int},Base.Slice}}

# The short convolution can read these rows at the packed projection's stride.
LifeAI._inkling2_kv_projection_rows(projected::CUDA.CuMatrix{Float32}, rows::UnitRange{Int},
        weights::CUDA.CuMatrix{Float32}) =
    size(projected, 2) > 1 ? view(projected, rows, :) :
    LifeAI._inkling2_projection_rows(projected, rows)

@inline function _inkling2_conv_value(x, history, row, position, taps)
    if position > 0
        return @inbounds x[row,position]
    end
    history === nothing && return 0f0
    return @inbounds history[row,taps - 1 + position]
end

@inline _inkling2_conv_coefficient(weight, ::Nothing, row, token, lag, taps, head) =
    @inbounds weight[row,taps - lag]

@inline _inkling2_conv_coefficient(weight, dynamic, row, token, lag, taps, head) =
    @inbounds weight[row,lag + 1] + dynamic[lag + 1,head,token]

function _inkling2_short_conv_kernel!(out, tail, x, history, weights, dynamic, heads, scale)
    index = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    width, tokens = size(x)
    taps = size(weights, 2)
    token = (index - 1) ÷ width + 1
    row = (index - 1) % width + 1
    if token <= tokens
        @inbounds value = x[row,token]
        head = (row - 1) ÷ (width ÷ heads) + 1
        for lag in 0:taps-1
            sample = _inkling2_conv_value(x, history, row, token - lag, taps)
            coeff = _inkling2_conv_coefficient(weights, dynamic, row, token, lag, taps, head)
            value += sample * coeff
        end
        @inbounds out[row,token] = value * scale
    end
    if token < taps
        position = tokens + token - (taps - 1)
        @inbounds tail[row,token] = _inkling2_conv_value(x, history, row, position, taps)
    end
    return
end

function LifeAI._inkling2_convolve(x::Union{CUDA.CuMatrix{Float32},_Inkling2CuProjectionRows}, history,
        weights::CUDA.CuMatrix{Float32}, dynamic=nothing, heads=1)
    width, tokens = size(x)
    taps = size(weights, 2)
    out = similar(parent(x), width, tokens)
    tail = similar(parent(x), width, taps - 1)
    scale = inv(sqrt(Float32(dynamic === nothing ? taps + 1 : 2taps + 1)))
    count = width * max(tokens, taps - 1)
    CUDA.@cuda threads=128 blocks=cld(count, 128) _inkling2_short_conv_kernel!(
        out, tail, x, history, weights, dynamic, Int32(heads), scale)
    return out, tail
end
