# Token scaling allows the routed experts to share one quantization of x.
# Each bucket retains its original token order, matrix dimensions and scale
# layout. The shared expert runs last through the ordinary MLP.
function _flint_prefill_routes(routes, experts, tokens)
    ids, weights = routes.expert_ids, routes.weights
    size(ids) == size(weights) && size(ids, 2) == tokens ||
        throw(DimensionMismatch("Flint routing shape mismatch"))
    ends = zeros(Int, experts)
    last_token = zeros(Int, experts)
    for token in axes(ids, 2), rank in axes(ids, 1)
        expert = ids[rank, token]
        last_token[expert] == token && throw(ArgumentError("duplicate Flint route for one token"))
        last_token[expert] = token
        ends[expert] += 1
    end
    capacity = maximum(ends)
    cumsum!(ends, ends)
    starts = [0; ends[1:end-1]]
    packet = Vector{Tuple{Int32,Float32}}(undef, length(ids))
    for token in axes(ids, 2), rank in axes(ids, 1)
        expert = ids[rank, token]
        index = starts[expert] += 1
        packet[index] = (Int32(token), weights[rank, token])
    end
    return (; ends, capacity, packet)
end

# The n=1 cuBLASLt plan takes device alpha and beta. For larger buckets
# token scales are applied *after* multiplication, as in the public GEMMs.
function _flint_prefill_gather_kernel!(packed, scales, globals, alphas, source, source_scales,
        source_globals, packet, offset, gate_scale, up_scale, single)
    token = CUDA.blockIdx().x
    thread = CUDA.threadIdx().x
    @inbounds column = packet[offset + token][1]
    if thread == 1
        @inbounds begin
            scale = source_globals[column]
            globals[token] = scale
            if single
                alphas[1] = gate_scale * scale
                alphas[2] = up_scale * scale
                alphas[4] = 0f0
            end
        end
    end
    row = thread
    while row <= size(packed, 1)
        @inbounds packed[row,token] = source[row,column]
        row += CUDA.blockDim().x
    end
    blocks = size(packed, 1) ÷ 8
    block_width = cld(blocks, 4) * 4
    block = thread - 1
    while block < blocks
        dst = _native_fp4_scale_offset(token-1, block, block_width)
        src = _native_fp4_scale_offset(column-1, block, block_width)
        @inbounds scales[dst] = source_scales[src]
        block += CUDA.blockDim().x
    end
    return
end

function _flint_prefill_silu_pack_kernel!(packed, scales, globals, alphas, gate, up, input_scales,
        down_scale, single)
    token = CUDA.blockIdx().x
    thread = CUDA.threadIdx().x
    @inbounds scale = input_scales[token]
    row = thread
    while row <= size(gate, 1)
        @inbounds begin
            g, u = gate[row,token], up[row,token]
            if !single
                g *= scale
                u *= scale
            end
            gate[row,token] = (g / (1f0 + exp(-g))) * u
        end
        row += CUDA.blockDim().x
    end
    # Each thread reduces the rows it just wrote; the block barriers in the
    # reduction and below make all rows and the new scale visible for packing.
    _native_fp4_token_amax!(globals, gate, token)
    CUDA.sync_threads()
    if single && thread == 1
        @inbounds alphas[3] = down_scale * globals[token]
    end
    blocks = size(packed, 1) ÷ 8
    block = thread - 1
    while block < blocks
        _native_fp4_token_pack_block!(packed, scales, globals, gate, blocks, token, block)
        block += CUDA.blockDim().x
    end
    return
end

function _flint_prefill_scatter_kernel!(result, down, globals, packet, offset, single)
    token = CUDA.blockIdx().x
    @inbounds column, factor = packet[offset + token]
    @inbounds scale = globals[token]
    row = CUDA.threadIdx().x
    while row <= size(result, 1)
        @inbounds begin
            value = down[row,token]
            single || (value *= scale)
            # The reference rounds the product before the indexed addition.
            result[row,column] += CUDA.mul_rn(value, factor)
        end
        row += CUDA.blockDim().x
    end
    return
end

function _flint_prefill_project!(out, weight, activation, alphas, slot, n, context, stream)
    if n == 1
        _native_fp4_decode_matmul!(out, weight, context, stream, activation.packed,
            activation.scales, pointer(alphas,slot), pointer(alphas,4))
    else
        _native_fp4_prefill_matmul!(out, weight, n, context, stream, activation.packed,
            activation.scales, 1f0)
    end
end

function _flint_prefill_group!(result, x, projections, plan, context, stream)
    sample = first(projections)
    input_k, intermediate_k = sample[1].padded_k, sample[3].padded_k
    capacity = plan.capacity
    packet = CUDA.CuArray(plan.packet)
    input = _native_fp4_token_storage(input_k, capacity)
    intermediate = _native_fp4_token_storage(intermediate_k, capacity)
    gate = CUDA.CuArray{Float32}(undef, size(sample[1],1), capacity)
    up = similar(gate)
    down = CUDA.CuArray{Float32}(undef, size(x,1), capacity)
    alphas = CUDA.CuArray{Float32}(undef, 4)
    source = _native_fp4_token_storage(input_k, size(x, 2))
    # All work for a layer is enqueued on one stream. Keep every temporary
    # and weight live until the last scatter, including on partial failures.
    GC.@preserve projections packet input intermediate gate up down alphas source x result begin
        try
            _native_fp4_token_activation!(source, x, input_k)
            offset = 0
            active = 0
            for stop in plan.ends
                n = stop - offset
                n == 0 && continue
                active += 1
                g, u, d = projections[active]
                CUDA.@cuda threads=256 blocks=n _flint_prefill_gather_kernel!(
                    input.packed, input.scales, input.globals, alphas, source.packed,
                    source.scales, source.globals, packet, offset, g.weight.global_scale, u.weight.global_scale, n == 1)
                _flint_prefill_project!(gate, g, input, alphas, 1, n, context, stream)
                _flint_prefill_project!(up, u, input, alphas, 2, n, context, stream)
                CUDA.@cuda threads=256 blocks=n _flint_prefill_silu_pack_kernel!(
                    intermediate.packed, intermediate.scales, intermediate.globals, alphas,
                    gate, up, input.globals, d.weight.global_scale, n == 1)
                _flint_prefill_project!(down, d, intermediate, alphas, 3, n, context, stream)
                # Top-k has distinct experts per token. Each bucket writes a
                # column at most once, and different buckets execute in order.
                CUDA.@cuda threads=256 blocks=n _flint_prefill_scatter_kernel!(
                    result, down, intermediate.globals, packet, offset, n == 1)
                offset = stop
            end
        finally
            CUDA.synchronize(stream)
        end
    end
    return result
end

function LifeAI._flint_prefill_experts(parameters, prefix, x::CUDA.CuMatrix{Float32}, routes, experts)
    fallback() = LifeAI._flint_prefill_experts_reference(parameters, prefix, x, routes, experts)
    hidden, tokens = size(x)
    hidden % 4 == 0 && tokens <= typemax(Int32) && !isempty(routes.expert_ids) || return fallback()
    plan = _flint_prefill_routes(routes, experts, tokens)
    active = findall(i -> plan.ends[i] > (i == 1 ? 0 : plan.ends[i-1]), 1:experts)
    projections = map(active) do expert
        base = prefix * "experts.$(expert-1)."
        (parameters[base * "gate_proj.weight"], parameters[base * "up_proj.weight"],
            parameters[base * "down_proj.weight"])
    end
    # Mixed weights, global scaling and padded output rows retain the reference.
    all(p -> all(w -> w isa CUDANVFP4Weight && w.activation_scaling === :token, p),
        projections) || return fallback()
    width = size(first(projections)[1], 1)
    width % 4 == 0 && all(p -> size(p[1]) == size(p[2]) == (width, hidden) &&
        size(p[3]) == (hidden, width), projections) || return fallback()
    device = CUDA.context()
    CUDA.context(x) == device || throw(ArgumentError("Flint input belongs to another CUDA context"))
    result = zero(x)
    lock(_FP4_GLOBAL_LOCK) do
        for group in projections, weight in group
            weight.closed && throw(ArgumentError("native NVFP4 weight is closed"))
            weight.context == device || throw(ArgumentError("Flint expert belongs to another CUDA context"))
        end
        context = _native_fp4_context()
        stream = _native_fp4_acquire_stream!(context)
        _flint_prefill_group!(result, x, projections, plan, context, stream)
    end
    return result .+ LifeAI._flint_mlp(parameters, prefix * "shared_expert.", x)
end
