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

function _inkling2_attention_softmax_kernel!(dots, bias, sink, window, scale)
    thread = CUDA.threadIdx().x
    stride = CUDA.blockDim().x
    column = CUDA.blockIdx().x
    keys, tokens, _ = size(dots)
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

function LifeAI._inkling2_attention_probabilities!(dots::CUDA.CuArray{Float32,3},
        bias, sink, window, _to, scale)
    keys, tokens, heads = size(dots)
    CUDA.@cuda threads=_inkling2_reduction_threads(keys) blocks=(tokens * heads) _inkling2_attention_softmax_kernel!(
        dots, bias, sink, Int32(window), scale)
    return dots
end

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

function _inkling2_normalize_kernel!(output, input, weight, parameter, mode)
    rows = size(input, 1)
    thread = CUDA.threadIdx().x
    offset = (CUDA.blockIdx().x - 1) * rows
    stride = CUDA.blockDim().x
    sum_squares = 0f0
    row = thread
    while row <= rows
        index = offset + row
        @inbounds value = _inkling2_norm_input(mode, input[index], weight, index)
        sum_squares += value * value
        row += stride
    end
    sum_squares = _inkling2_reduce_block(sum_squares, _flint_long_warp_sum, 0f0)
    factor = _inkling2_norm_factor(mode, sum_squares, rows, parameter)
    row = thread
    while row <= rows
        index = offset + row
        @inbounds value = _inkling2_norm_input(mode, input[index], weight, index)
        @inbounds output[index] = _inkling2_norm_output(mode, value, factor, weight, index)
        row += stride
    end
    return
end

function _inkling2_normalize(input, weight, parameter, mode)
    output = similar(input)
    isempty(input) && return output
    rows = size(input, 1)
    CUDA.@cuda threads=_inkling2_reduction_threads(rows) blocks=(length(input) ÷ rows) _inkling2_normalize_kernel!(
        output, input, weight, Float32(parameter), mode)
    return output
end

const _Inkling2NormalizationWeight = Union{Float32,CUDA.CuArray{Float32}}

LifeAI._inkling2_rms(input::CUDA.CuArray{Float32}, eps, weight::_Inkling2NormalizationWeight=1f0) =
    _inkling2_normalize(input, weight, eps, Val(:rms))

LifeAI._inkling2_clip(input::CUDA.CuArray{Float32}, threshold, weight::_Inkling2NormalizationWeight=1f0) =
    _inkling2_normalize(input, weight, threshold, Val(:clip))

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

function LifeAI._inkling2_convolve(x::CUDA.CuArray{Float32,2}, history,
        weights::CUDA.CuArray{Float32,2}, dynamic=nothing, heads=1)
    width, tokens = size(x)
    taps = size(weights, 2)
    out = similar(x)
    tail = similar(x, width, taps - 1)
    scale = inv(sqrt(Float32(dynamic === nothing ? taps + 1 : 2taps + 1)))
    count = width * max(tokens, taps - 1)
    CUDA.@cuda threads=128 blocks=cld(count, 128) _inkling2_short_conv_kernel!(
        out, tail, x, history, weights, dynamic, Int32(heads), scale)
    return out, tail
end
