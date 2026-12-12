# Fused Float32 kernels used by Flint's CUDA decode path. FP4 projections stay
# in flint_nvfp4_native.jl; these operations do not change the weight format.
const _FLINT_DECODE_KERNEL_LOCK = ReentrantLock()
const _FLINT_DECODE_KERNEL_CONTEXTS = Dict{Any,Any}()
const _FLINT_ROPE_WINDOW = 2048
const _FlintDecodeDeviceMemory = parentmodule(CUDA.CuArray).DeviceMemory
const _FlintRoPETable = Tuple{CUDA.CuArray{Float32,2,_FlintDecodeDeviceMemory},
    CUDA.CuArray{Float32,2,_FlintDecodeDeviceMemory}}

struct _FlintGreedyScratch
    values::CUDA.CuArray{Float32,1,_FlintDecodeDeviceMemory}
    indices::CUDA.CuArray{Int32,1,_FlintDecodeDeviceMemory}
    token::CUDA.CuArray{Int32,1,_FlintDecodeDeviceMemory}
end

mutable struct _FlintDecodeKernelContext
    rope_tables::Dict{Tuple{Int,Float32,Int},_FlintRoPETable}
    rope_order::Vector{Tuple{Int,Float32,Int}}
    greedy::Union{Nothing,_FlintGreedyScratch}
    norm_warps::Dict{Int,Int}
end

function _flint_decode_kernel_context()::_FlintDecodeKernelContext
    return get!(_FLINT_DECODE_KERNEL_CONTEXTS, CUDA.context()) do
        _FlintDecodeKernelContext(
            Dict{Tuple{Int,Float32,Int},_FlintRoPETable}(),
            Tuple{Int,Float32,Int}[], nothing, Dict{Int,Int}())
    end
end

function _flint_norm_kernel!(output, input, weight, epsilon, rows)
    thread = CUDA.threadIdx().x
    column = CUDA.blockIdx().x - 1
    offset = column * rows
    total = 0f0
    row = thread
    while row <= rows
        @inbounds value = input[offset+row]
        total += value * value
        row += CUDA.blockDim().x
    end
    shared = CUDA.CuStaticSharedArray(Float32, 256)
    @inbounds shared[thread] = total
    CUDA.sync_threads()
    width = 128
    while width > 0
        if thread <= width
            @inbounds shared[thread] += shared[thread+width]
        end
        CUDA.sync_threads()
        width ÷= 2
    end
    @inbounds factor = inv(sqrt(shared[1] / Float32(rows) + epsilon))
    row = thread
    while row <= rows
        @inbounds output[offset+row] = (input[offset+row] * factor) * weight[row]
        row += CUDA.blockDim().x
    end
    return
end

function LifeAI._flint_norm(input::CUDA.CuArray{Float32,N}, weight::CUDA.CuVector{Float32}, epsilon) where N
    rows = size(input,1)
    rows > 0 || throw(ArgumentError("Flint normalization axis must be nonempty"))
    length(weight) == rows || throw(DimensionMismatch("Flint normalization weight width mismatch"))
    CUDA.context(input) == CUDA.context(weight) == CUDA.context() ||
        throw(ArgumentError("Flint normalization arrays must belong to the active CUDA context"))
    output = similar(input)
    isempty(input) && return output
    CUDA.@cuda threads=256 blocks=length(input)÷rows _flint_norm_kernel!(
        output, input, weight, Float32(epsilon), rows)
    return output
end

# The generic BF16 path uses CUDA.jl's sum(abs2, ...; dims=1). Its reduction
# order differs from the Float32-weight kernel above. Reuse the same launch
# planner as Qwen3 and cache only the number of warps per reduction block.
# Only the hidden and two head layouts use this cache. Serial reductions bypass it.
function _flint_norm_warps(input, columns)
    return lock(_FLINT_DECODE_KERNEL_LOCK) do
        cache = _flint_decode_kernel_context().norm_warps
        get!(cache, columns) do
            dest = similar(input, (1, Base.tail(size(input))...))
            plan = _qwen3_build_abs2_plan(dest, input)
            if columns == 1
                # All 2,048 values must be reduced once before the final
                # partial sums. Devices using serial row loops take the fallback.
                plan.mode === :partial && 2 <= plan.blocks <= 8 &&
                    plan.threads % 32 == 0 && 256 <= plan.threads <= 1024 &&
                    cld(2048, plan.threads) == plan.blocks || return 0
            else
                plan.mode === :single && plan.threads == 128 || return 0
            end
            plan.threads ÷ 32
        end
    end
end

@inline function _flint_bf16_norm_factor(input, base, epsilon, group_warps, ::Val{rows}, branch=nothing) where rows
    thread = CUDA.threadIdx().x
    warp, lane = fldmod1(thread, 32)
    # Slots 1:64 hold warp sums. The last eight hold sums of the original
    # reduction blocks, in the order CUDA.jl's second launch would read them.
    sums = CUDA.CuStaticSharedArray(Float32, 72)
    row = thread
    while row <= rows
        @inbounds value = input[base + row]
        if branch !== nothing
            @inbounds value += branch[base + row]
            @inbounds input[base + row] = value
        end
        partial = _qwen3_reduce_warp(value * value)
        if lane == 1
            @inbounds sums[(row - 1) ÷ 32 + 1] = partial
        end
        row += CUDA.blockDim().x
    end
    CUDA.sync_threads()
    groups = cld(rows ÷ 32, group_warps)
    if warp <= groups
        i = (warp - 1) * group_warps + lane
        @inbounds partial = lane <= group_warps && i <= rows ÷ 32 ? sums[i] : 0f0
        total = _qwen3_reduce_warp(partial)
        if lane == 1
            @inbounds sums[64 + warp] = total
        end
    end
    CUDA.sync_threads()
    if warp == 1
        @inbounds partial = lane <= groups ? sums[64 + lane] : 0f0
        total = rows == 128 ? partial : _qwen3_reduce_warp(partial)
        if lane == 1
            @inbounds sums[1] = inv(sqrt(total / Float32(rows) + epsilon))
        end
    end
    CUDA.sync_threads()
    @inbounds return sums[1]
end

function _flint_bf16_norm_kernel!(output, input, weight, epsilon, group_warps, ::Val{rows}) where rows
    thread = CUDA.threadIdx().x
    base = (CUDA.blockIdx().x - 1) * rows
    factor = _flint_bf16_norm_factor(input, base, epsilon, group_warps, Val(rows))
    row = thread
    while row <= rows
        @inbounds output[base + row] = (input[base + row] * factor) * Float32(weight[row])
        row += CUDA.blockDim().x
    end
    return
end

function LifeAI._flint_norm(input::CUDA.CuArray{Float32,N}, weight::CUDA.CuVector{BFloat16}, epsilon) where N
    rows = size(input, 1)
    rows > 0 || throw(ArgumentError("Flint normalization axis must be nonempty"))
    length(weight) == rows || throw(DimensionMismatch("Flint normalization weight width mismatch"))
    CUDA.context(input) == CUDA.context(weight) == CUDA.context() ||
        throw(ArgumentError("Flint normalization arrays must belong to the active CUDA context"))
    isempty(input) && return similar(input)
    if (N == 2 && size(input) == (2048, 1)) ||
            (N == 3 && rows == 128 && size(input, 2) in (4, 32) && size(input, 3) == 1)
        columns = size(input, 2)
        warps = _flint_norm_warps(input, columns)
        if warps > 0
            output = similar(input)
            CUDA.@cuda threads=(N == 2 ? 256 : 128) blocks=columns _flint_bf16_norm_kernel!(
                output, input, weight, Float32(epsilon), warps, Val(N == 2 ? 2048 : 128))
            return output
        end
    end
    # Retain the original reduction for prefill and other geometries. Convert
    # weights within the final broadcast, avoiding a separate Float32 vector.
    w = reshape(weight, :, ntuple(_ -> 1, N-1)...)
    return input .* inv.(sqrt.(sum(abs2, input; dims=1) ./ rows .+ Float32(epsilon))) .* Float32.(w)
end

function _flint_rope_tables(d, theta, base)::_FlintRoPETable
    context = _flint_decode_kernel_context()
    key = (d, Float32(theta), base)
    return get!(context.rope_tables, key) do
        if length(context.rope_tables) >= 8
            # A cache miss occurs only once per position window. Complete all
            # context streams before evicting a table another task may read.
            CUDA.device_synchronize()
            delete!(context.rope_tables, popfirst!(context.rope_order))
        end
        half = d ÷ 2
        # Match the existing CPU frequency/angle/trigonometric computation.
        # Preparing one window avoids GPU pow/sin/cos approximation differences
        # and replaces repeated per-layer tiny host-to-device transfers.
        frequencies = Float32(theta) .^ (-Float32.(0:half-1) .* (2f0 / d))
        angles = reshape(frequencies, half, 1) .*
            reshape(Float32.(base:base+_FLINT_ROPE_WINDOW-1), 1, :)
        cosine = CUDA.CuArray{Float32,2,_FlintDecodeDeviceMemory}(cos.(angles))
        sine = CUDA.CuArray{Float32,2,_FlintDecodeDeviceMemory}(sin.(angles))
        CUDA.synchronize()
        push!(context.rope_order, key)
        (cosine, sine)
    end
end

# Query/key normalization and rotary embedding share the same 128 rows.
# For long chunks CUDA.jl can select a serial reduction over the full input.
# Compute these sums before splitting the writes across cached RoPE tables.
function _flint_bf16_rotary_kernel!(out, input, weight, epsilon, warps, totals,
        cosine, sine, start_column, first_position)
    local_column = CUDA.blockIdx().x - 1
    column = start_column + local_column
    base = column * 128
    factor = if totals === nothing
        _flint_bf16_norm_factor(input, base, epsilon, warps, Val(128))
    else
        @inbounds inv(sqrt(totals[column+1] / 128f0 + epsilon))
    end
    row = CUDA.threadIdx().x
    if row <= 64
        pos = first_position + local_column ÷ size(input,2)
        @inbounds begin
            a = (input[base+row] * factor) * Float32(weight[row])
            b = (input[base+row+64] * factor) * Float32(weight[row+64])
            c, s = cosine[row,pos], sine[row,pos]
            out[base+row] = a*c - b*s
            out[base+row+64] = b*c + a*s
        end
    end
    return
end

function LifeAI._flint_prepare_heads(input::CUDA.CuArray{Float32,3}, weight::CUDA.CuVector{BFloat16},
        epsilon, positions, theta; reuse_input=false)
    rows, heads, tokens = size(input)
    if rows != 128 || !(heads in (4,32)) || tokens == 0 ||
            !(positions === nothing || (positions isa AbstractUnitRange{<:Integer} && length(positions) == tokens))
        return invoke(LifeAI._flint_prepare_heads, Tuple{Any,Any,Any,Any,Any}, input, weight,
            epsilon, positions, theta)
    end
    length(weight) == rows || throw(DimensionMismatch("Flint normalization weight width mismatch"))
    CUDA.context(input) == CUDA.context(weight) == CUDA.context() ||
        throw(ArgumentError("Flint normalization arrays must belong to the active CUDA context"))
    # The reduction policy depends on the original column count, including
    # when a single request crosses two different RoPE windows.
    serial = tokens > 1 && heads*tokens >= CUDA.CUDACore.serial_mapreduce_threshold(CUDA.device())
    warps = serial ? 0 : _flint_norm_warps(input, heads)
    # Private Q/K projections can be normalized in place. The reduction
    # finishes before any stores, and each rotary lane owns both of its rows.
    if positions === nothing && warps == 0
        return LifeAI._flint_norm(input, weight, epsilon)
    end
    out = reuse_input ? input : similar(input)
    if positions === nothing
        CUDA.@cuda threads=128 blocks=heads*tokens _flint_bf16_norm_kernel!(
            out, input, weight, Float32(epsilon), warps, Val(128))
        return out
    end
    totals = warps == 0 ? sum(abs2, input; dims=1) : nothing
    offset = 0
    while offset < tokens
        position = Int(first(positions)) + offset
        base = fld(position, _FLINT_ROPE_WINDOW) * _FLINT_ROPE_WINDOW
        count = min(tokens - offset, _FLINT_ROPE_WINDOW - (position - base))
        cosine, sine = (lock(_FLINT_DECODE_KERNEL_LOCK) do
            _flint_rope_tables(rows, theta, base)
        end)::_FlintRoPETable
        GC.@preserve cosine sine begin
            CUDA.@cuda threads=128 blocks=heads*count _flint_bf16_rotary_kernel!(
                out, input, weight, Float32(epsilon), warps, totals, cosine, sine,
                heads*offset, position-base+1)
        end
        offset += count
    end
    return out
end

function _flint_rope_kernel!(output, input, cosine, sine, first_position, base)
    index = (CUDA.blockIdx().x-1) * CUDA.blockDim().x + CUDA.threadIdx().x
    stride = CUDA.blockDim().x * CUDA.gridDim().x
    half = size(input,1) ÷ 2
    heads = size(input,2)
    total = half * heads * size(input,3)
    while index <= total
        row = (index-1) % half + 1
        head = ((index-1) ÷ half) % heads + 1
        token = (index-1) ÷ (half*heads)
        position = first_position + token - base + 1
        @inbounds begin
            c, s = cosine[row,position], sine[row,position]
            a, b = input[row,head,token+1], input[row+half,head,token+1]
            output[row,head,token+1] = a*c - b*s
            output[row+half,head,token+1] = b*c + a*s
        end
        index += stride
    end
    return
end

function LifeAI._flint_rope(input::CUDA.CuArray{Float32,3}, positions::AbstractUnitRange{<:Integer}, theta)
    d, heads, tokens = size(input)
    # The ordinary path handles arbitrary ranges and chunks spanning windows.
    # Decode and normal short prefills stay in the fused cache-backed path.
    if isodd(d) || d == 0 || length(positions) != tokens || tokens == 0
        return invoke(LifeAI._flint_rope, Tuple{Any,Any,Any}, input, positions, theta)
    end
    first_position, last_position = Int(first(positions)), Int(last(positions))
    base = fld(first_position, _FLINT_ROPE_WINDOW) * _FLINT_ROPE_WINDOW
    if last_position >= base + _FLINT_ROPE_WINDOW
        return invoke(LifeAI._flint_rope, Tuple{Any,Any,Any}, input, positions, theta)
    end
    CUDA.context(input) == CUDA.context() ||
        throw(ArgumentError("Flint RoPE input must belong to the active CUDA context"))
    cosine, sine = (lock(_FLINT_DECODE_KERNEL_LOCK) do
        _flint_rope_tables(d, theta, base)
    end)::_FlintRoPETable
    output = similar(input)
    pairs = (d ÷ 2) * heads * tokens
    GC.@preserve cosine sine begin
        CUDA.@cuda threads=256 blocks=cld(pairs,256) _flint_rope_kernel!(
            output, input, cosine, sine, first_position, base)
    end
    return output
end

@inline function _flint_argmax_merge(value, index, other_value, other_index)
    if index == 0 || other_index == 0
        return 0f0, Int32(0)
    end
    # Julia argmax uses total floating-point order: +0 wins over -0; exact
    # ties retain the first index. Nonfinite values are rejected separately.
    return isless(value, other_value) || (isequal(value,other_value) && other_index < index) ?
        (other_value,other_index) : (value,index)
end

function _flint_greedy_partials_kernel!(values, indices, logits)
    thread = CUDA.threadIdx().x
    index = (CUDA.blockIdx().x-1) * CUDA.blockDim().x + thread
    stride = CUDA.blockDim().x * CUDA.gridDim().x
    best_value, best_index = -Inf32, typemax(Int32)
    invalid = false
    while index <= length(logits)
        @inbounds value = logits[index]
        if isfinite(value)
            best_value, best_index = _flint_argmax_merge(best_value,best_index,value,Int32(index))
        else
            invalid = true
        end
        index += stride
    end
    invalid && (best_index = Int32(0))
    shared_values = CUDA.CuStaticSharedArray(Float32,256)
    shared_indices = CUDA.CuStaticSharedArray(Int32,256)
    @inbounds shared_values[thread], shared_indices[thread] = best_value, best_index
    CUDA.sync_threads()
    width = 128
    while width > 0
        if thread <= width
            @inbounds shared_values[thread],shared_indices[thread] = _flint_argmax_merge(
                shared_values[thread],shared_indices[thread],
                shared_values[thread+width],shared_indices[thread+width])
        end
        CUDA.sync_threads()
        width ÷= 2
    end
    if thread == 1
        @inbounds values[CUDA.blockIdx().x],indices[CUDA.blockIdx().x] = shared_values[1],shared_indices[1]
    end
    return
end

function _flint_greedy_final_kernel!(token, values, indices, count)
    thread = CUDA.threadIdx().x
    shared_values = CUDA.CuStaticSharedArray(Float32,256)
    shared_indices = CUDA.CuStaticSharedArray(Int32,256)
    @inbounds begin
        shared_values[thread] = thread <= count ? values[thread] : -Inf32
        shared_indices[thread] = thread <= count ? indices[thread] : typemax(Int32)
    end
    CUDA.sync_threads()
    width = 128
    while width > 0
        if thread <= width
            @inbounds shared_values[thread],shared_indices[thread] = _flint_argmax_merge(
                shared_values[thread],shared_indices[thread],
                shared_values[thread+width],shared_indices[thread+width])
        end
        CUDA.sync_threads()
        width ÷= 2
    end
    thread == 1 && (@inbounds token[1] = shared_indices[1])
    return
end

function LifeAI._flint_sample_token(logits::CUDA.CuArray{Float32,2}, rng::LifeAI.AbstractRNG;
        temperature::Real=1f0, top_k=nothing, top_p=nothing, sample_uniform=nothing)
    LifeAI._sampling_length(logits,"logits")
    temperature isa Bool && throw(ArgumentError("`temperature` must not be Bool"))
    temperature >= 0 || throw(ArgumentError("`temperature` must be non-negative"))
    if temperature != 0
        return LifeAI._sample_token(vec(Array(logits)),rng;temperature,top_k,top_p,sample_uniform)
    end
    CUDA.context(logits) == CUDA.context() ||
        throw(ArgumentError("Flint sampling input must belong to the active CUDA context"))
    return lock(_FLINT_DECODE_KERNEL_LOCK) do
        context = _flint_decode_kernel_context()
        if context.greedy === nothing
            context.greedy = _FlintGreedyScratch(CUDA.CuArray{Float32,1,_FlintDecodeDeviceMemory}(undef,256),
                CUDA.CuArray{Int32,1,_FlintDecodeDeviceMemory}(undef,256),
                CUDA.CuArray{Int32,1,_FlintDecodeDeviceMemory}(undef,1))
        end
        scratch = context.greedy::_FlintGreedyScratch
        blocks = min(cld(length(logits),1024),256)
        CUDA.@cuda threads=256 blocks=blocks _flint_greedy_partials_kernel!(
            scratch.values,scratch.indices,logits)
        CUDA.@cuda threads=256 blocks=1 _flint_greedy_final_kernel!(
            scratch.token,scratch.values,scratch.indices,blocks)
        token = Int(only(Array(scratch.token)))
        token != 0 || throw(ArgumentError("`logits` contains non-finite values"))
        return token
    end
end
function _flint_merge_decode_experts_kernel!(output, shared, values, factors)
    index = (CUDA.blockIdx().x - 1) * CUDA.blockDim().x + CUDA.threadIdx().x
    index <= length(output) || return
    value = 0f0
    @inbounds for expert in eachindex(values)
        value += values[expert][index] * factors[expert]
    end
    @inbounds output[index] = value + shared[index]
    return
end

function LifeAI._flint_merge_decode_experts(shared::CUDA.CuMatrix{Float32},
        values::NTuple{N,CUDA.CuMatrix{Float32}}, factors::NTuple{N,Float32}; output=nothing) where {N}
    if output === nothing
        output = similar(shared)
    else
        size(output) == size(shared) || throw(DimensionMismatch("Flint expert merge shape mismatch"))
        CUDA.context(output) == CUDA.context(shared) == CUDA.context() ||
            throw(ArgumentError("Flint expert merge context mismatch"))
    end
    CUDA.@cuda threads=256 blocks=cld(length(output), 256) _flint_merge_decode_experts_kernel!(
        output, shared, values, factors)
    return output
end
