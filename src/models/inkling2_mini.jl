"""
    Inkling2MiniCache(model; capacity, prefill_expert_cache_bytes=0)

Request-local state. A positive expert-cache budget allows the packed CUDA
backend to retain expanded BF16 weights for recurrent projections across
prefill chunks. The budget counts retained projection buffers. A reset or
single-token forward releases those weights.
Each visit to a shared decoder layer has its own K/V and
convolution history. Global K/V storage grows on demand within `capacity`;
sliding visits reuse bounded storage for their retained suffix. Only the state
through `position` is committed.
"""
mutable struct Inkling2MiniCache{M}
    model::M
    capacity::Int
    position::Int
    visits::Vector{Any}
    prefill_expert_cache_bytes::Int
    prefill_experts::Any
end

Inkling2MiniCache{M}(model, capacity, position, visits) where {M} =
    Inkling2MiniCache{M}(model, capacity, position, visits, 0, nothing)

Inkling2MiniCache(model, capacity::Int, position::Int, visits::Vector{Any}) =
    Inkling2MiniCache(model, capacity, position, visits, 0, nothing)

function _inkling2_prefill_expert_budget(bytes)
    budget = _strict_host_int(bytes, "Inkling 2 prefill expert cache bytes")
    budget >= 0 || throw(ArgumentError("Inkling 2 prefill expert cache bytes must be nonnegative"))
    return budget
end

function Inkling2MiniCache(model::Inkling2MiniModel; capacity::Integer,
        prefill_expert_cache_bytes::Integer=0)
    c = model.config.text
    limit = _strict_host_int(capacity, "Inkling 2 cache capacity")
    0 < limit <= c.max_context || throw(ArgumentError("Inkling 2 cache capacity is out of range"))
    visits = c.layers + (c.passes - 1) * (c.core_end - c.core_start)
    budget = _inkling2_prefill_expert_budget(prefill_expert_cache_bytes)
    return Inkling2MiniCache(model, limit, 0, Any[nothing for _ in 1:visits], budget, nothing)
end

_inkling2_release_request_experts!(::Nothing) = nothing
_inkling2_failed_prefill_experts!(::Nothing, error) = false

function _inkling2_clear_prefill_experts!(cache::Inkling2MiniCache)
    retained = cache.prefill_experts
    cache.prefill_experts = nothing
    _inkling2_release_request_experts!(retained)
    return nothing
end

function reset_inkling2_cache!(cache::Inkling2MiniCache)
    _inkling2_clear_prefill_experts!(cache)
    fill!(cache.visits, nothing)
    cache.position = 0
    return cache
end

@inline _inkling2_sigmoid(x) = inv(1f0 + exp(-x))
@inline _inkling2_softcap(x, cap) = cap * tanh(x / cap)

function _inkling2_rms(x, eps, weight=1f0)
    return x .* (inv.(sqrt.(sum(abs2, x; dims=1) ./ size(x,1) .+ eps))) .* weight
end

function _inkling2_clip(x, threshold, weight=1f0)
    weighted = weight === 1f0 ? x : x .* weight
    return weighted .* min.(1f0, threshold ./ (sqrt.(sum(abs2, weighted; dims=1)) .+ 1f-6))
end

# Moving a singleton token axis for decode requires only a metadata change.
_inkling2_head_major(x, rows, heads, tokens) = tokens == 1 ?
    reshape(x, rows, 1, heads) : permutedims(x, (1,3,2))

function _inkling2_convolve(x, history, weights, dynamic=nothing, heads=1)
    width, tokens = size(x)
    taps = size(weights, 2)
    if history === nothing
        history = fill!(similar(x, width, taps-1), 0f0)
    end
    context = hcat(history, x)
    out = copy(x)
    for lag in 0:taps-1
        start = taps - lag
        values = view(context, :, start:start+tokens-1)
        if dynamic === nothing
            # Conv1d stores its taps from oldest to newest.
            out .+= values .* view(weights, :, taps-lag)
        else
            # Dynamic convolution stores tap zero at the current token.
            dims = (width ÷ heads, heads, tokens)
            coeff = reshape(view(weights, :, lag+1), dims[1], heads, 1)
            projected = reshape(view(dynamic, lag+1, :, :), 1, heads, tokens)
            reshape(out, dims) .+= reshape(values, dims) .* (coeff .+ projected)
        end
    end
    scale = inv(sqrt(Float32(dynamic === nothing ? taps + 1 : 2taps + 1)))
    return out .* scale, context[:, tokens+1:end]
end

function _inkling2_kv_convolve(states, conv, x, history, d, heads)
    dynamic = conv.dynamic === nothing ? nothing :
        reshape(conv.dynamic * x, size(conv.static,2), heads, :)
    states, tail = _inkling2_convolve(states, history, conv.static, dynamic, heads)
    return reshape(states, d, heads, :), tail
end

function _inkling2_attention_probabilities!(dots, bias, sink, window, to, scale)
    keys, tokens, heads = size(dots)
    extent = size(bias, 1)
    # Query and key positions share an origin at the end of the cache.
    kp = to(collect(1:keys))
    qp = reshape(to(collect(keys-tokens+1:keys)), 1, tokens)
    distance = qp .- kp
    offsets = reshape(to(collect(0:extent:extent*(tokens*heads-1))), 1, tokens, heads)
    index = clamp.(distance, 0, extent-1) .+ offsets .+ 1
    position_bias = ifelse.((0 .<= distance) .& (distance .< extent), bias[index], 0f0)
    allowed = 0 .<= distance
    window > 0 && (allowed = allowed .& (distance .< window))
    scores = ifelse.(allowed, dots .* scale .+ position_bias, -Inf32)

    maximum_score = max.(maximum(scores; dims=1), sink)
    numerator = exp.(scores .- maximum_score)
    return numerator ./ (sum(numerator; dims=1) .+ exp.(sink .- maximum_score))
end

# The single-token rows are contiguous even though the multi-token slices
# have a larger leading stride than their logical size.
_inkling2_projection_rows(projected, rows) = size(projected, 2) == 1 ?
    reshape(view(vec(projected), rows), :, 1) : projected[rows,:]

_inkling2_kv_projection_rows(projected, rows, weights) =
    _inkling2_projection_rows(projected, rows)

_inkling2_key_scores(keys, queries) = batched_mul(NNlib.batched_transpose(keys), queries)
_inkling2_value_context(values, probabilities) = batched_mul(values, probabilities)

_inkling2_attention_workspace(x) = nothing
_inkling2_release_attention_workspace!(::Nothing) = nothing

function _inkling2_attention_context(k, v, q, rel_proj, rel, sink, tokens, heads, window, to, scale, workspace)
    keys = size(k, 2)
    dots = reshape(_inkling2_key_scores(k, q), keys, tokens, heads)
    bias = rel_proj * rel
    probability = _inkling2_attention_probabilities!(dots, bias, sink, window, to, scale)
    return _inkling2_value_context(v, reshape(probability, keys, size(q, 2), size(q, 3)))
end


function _inkling2_append_global_kv(k, v, visit, past, limit)
    visit === nothing && return k, v, (keys=k, values=v)

    storage = visit.kv_storage
    allocated = size(storage.keys, 2)
    active = past + size(k, 2)
    if active > allocated
        # Grow geometrically up to the request limit to amortize prefix
        # copies without reserving the full context on the first forward.
        capacity = max(active, allocated + min(allocated, limit - allocated))
        dims = (size(k, 1), capacity, size(k, 3))
        storage = (keys=similar(k, dims), values=similar(v, dims))
        storage.keys[:, 1:past, :] .= visit.keys
        storage.values[:, 1:past, :] .= visit.values
        allocated = capacity
    end

    # Only the uncommitted tail is writable. If a later visit or the output
    # projection fails, the old logical views and position still describe
    # the same prefix, and retry overwrites the tail.
    storage.keys[:, past+1:active, :] .= k
    storage.values[:, past+1:active, :] .= v
    active == allocated && return storage.keys, storage.values, storage
    return view(storage.keys, :, 1:active, :), view(storage.values, :, 1:active, :), storage
end

function _inkling2_kv_views(storage, range)
    if first(range) == 1 && length(range) == size(storage.keys, 2)
        return storage.keys, storage.values
    end
    return view(storage.keys, :, range, :), view(storage.values, :, range, :)
end

function _inkling2_sliding_capacity(window, limit)
    span = min(window, limit)
    return span + min(max(1, span ÷ 4), limit - span)
end

function _inkling2_append_sliding_kv(k, v, visit, capacity)
    tokens = size(k, 2)
    history = visit === nothing ? 0 : length(visit.kv_range)
    history == 0 && return (keys=k, values=v), 1:tokens

    storage = visit.kv_storage
    allocated = size(storage.keys, 2)
    start, tail = first(visit.kv_range), last(visit.kv_range)
    if tokens > allocated - tail
        # Pack the live suffix into fresh storage when the old bank fills.
        # Keeping the old bank intact lets a failed forward be retried.
        length_needed = history + tokens
        grown = allocated + min(allocated, capacity - allocated)
        dims = (size(k, 1), max(length_needed, grown), size(k, 3))
        storage = (keys=similar(k, dims), values=similar(v, dims))
        storage.keys[:, 1:history, :] .= visit.keys
        storage.values[:, 1:history, :] .= visit.values
        start, tail = 1, history
    end
    storage.keys[:, tail+1:tail+tokens, :] .= k
    storage.values[:, tail+1:tail+tokens, :] .= v
    return storage, start:tail+tokens
end

function _inkling2_projected_q_rel(projected, attn, c, d, heads, tau)
    tokens = size(projected, 2)
    r = c.relative_dim
    q = reshape(_inkling2_projection_rows(projected, 1:d*heads), d, heads, tokens)
    q = _inkling2_clip(q, c.qk_clip, attn.l2q)
    rel = reshape(_inkling2_projection_rows(projected, d*heads .+ (1:r*heads)), r, heads, tokens)
    rel = _inkling2_clip(rel, c.relative_clip, attn.l2rel)
    if tau !== nothing
        q = q .* reshape(tau, 1, 1, :)
        rel = rel .* reshape(tau, 1, 1, :)
    end
    return _inkling2_head_major(q, d, heads, tokens), _inkling2_head_major(rel, r, heads, tokens)
end

function _inkling2_projected_attention_output(context, projected, gate_rows, d, heads)
    tokens = size(projected, 2)
    out = reshape(context, d, tokens, heads)
    out = tokens == 1 ? out : permutedims(out, (1,3,2))
    gate = _inkling2_sigmoid.(view(projected, gate_rows, :))
    return reshape(out, d*heads, tokens) .* gate
end

function _inkling2_text_attention(model, attn, sliding, inputs, visit, past, limit, workspace=nothing)
    c = model.config.text
    q_input, k_input, v_input = inputs
    d, heads, kv_heads = _inkling2_heads(c, sliding)
    tokens = size(q_input, 2)
    q_rows = 1:d*heads
    rel_rows = last(q_rows) .+ (1:c.relative_dim*heads)
    sink_rows = last(rel_rows) .+ (1:heads)
    gate_rows = last(sink_rows) .+ q_rows
    shared_kv = sliding && q_input === k_input && q_input === v_input
    input_proj = sliding && !shared_kv ? view(attn.input_proj, 1:last(gate_rows), :) : attn.input_proj
    projected = input_proj * q_input
    tau = if !sliding && past + tokens > c.log_floor
        model.device(Float32[1f0 + c.log_alpha * log(max(1f0, p / Float32(c.log_floor)))
            for p in past+1:past+tokens])
    else
        nothing
    end
    q, rel = _inkling2_projected_q_rel(projected, attn, c, d, heads, tau)
    if shared_kv
        k_rows = last(gate_rows) .+ (1:d*kv_heads)
        v_rows = last(k_rows) .+ (1:d*kv_heads)
        k_states = _inkling2_kv_projection_rows(projected, k_rows, attn.kconv.static)
        v_states = _inkling2_kv_projection_rows(projected, v_rows, attn.vconv.static)
    else
        k_states, v_states = attn.k * k_input, attn.v * v_input
    end
    k, k_tail = _inkling2_kv_convolve(k_states, attn.kconv, k_input,
        visit === nothing ? nothing : visit.k_tail, d, kv_heads)
    v, v_tail = _inkling2_kv_convolve(v_states, attn.vconv, v_input,
        visit === nothing ? nothing : visit.v_tail, d, kv_heads)
    k = _inkling2_head_major(_inkling2_clip(k, c.qk_clip), d, kv_heads, tokens)
    v = _inkling2_head_major(_inkling2_rms(v, c.eps), d, kv_heads, tokens)
    if sliding
        sliding_capacity = _inkling2_sliding_capacity(c.window, limit)
        kv_storage, kv_range = _inkling2_append_sliding_kv(k, v, visit, sliding_capacity)
        k, v = _inkling2_kv_views(kv_storage, kv_range)
    else
        k, v, kv_storage = _inkling2_append_global_kv(k, v, visit, past, limit)
        kv_range = 1:size(k, 2)
    end
    keys = size(k, 2)
    group = heads ÷ kv_heads
    # Fold the query heads sharing a KV head into the GEMM's token axis.
    # The KV cache stays grouped throughout attention.
    q_grouped = reshape(q, d, tokens*group, kv_heads)
    sink = view(projected, sink_rows, :)
    sink = reshape(tokens == 1 ? sink : permutedims(sink), 1, tokens, heads)
    context = _inkling2_attention_context(k, v, q_grouped, attn.rel_proj,
        reshape(rel, c.relative_dim, :), sink, tokens, heads, sliding ? c.window : 0,
        model.device, inv(sqrt(Float32(d))), workspace)
    out = _inkling2_projected_attention_output(context, projected, gate_rows, d, heads)
    if sliding && keys >= c.window
        tail = last(kv_range)
        kv_range = (tail - c.window + 2):tail
        if size(kv_storage.keys, 2) > sliding_capacity
            # An oversized prefill needs the full working range for attention.
            # Retain only the window suffix once attention has consumed it.
            k, v = kv_storage.keys[:,kv_range,:], kv_storage.values[:,kv_range,:]
            kv_storage = (keys=k, values=v)
            kv_range = 1:length(kv_range)
        else
            k, v = _inkling2_kv_views(kv_storage, kv_range)
        end
    end
    return attn.o * out,
        (keys=k, values=v, kv_storage=kv_storage, kv_range=kv_range, k_tail=k_tail, v_tail=v_tail)
end

function _inkling2_dequantize(experts::_Inkling2NVFP4Experts, expert::Int, shifts)
    packed = selectdim(experts.packed, 3, expert)
    scales = selectdim(experts.scales, 3, expert)
    blocks, rows = size(scales)
    codes = reshape(packed, 1, 8, blocks, rows)
    steps = reshape(scales, 1, 1, blocks, rows)
    weight = _nvfp4_decode_e2m1.((codes .>> shifts) .& 0x0f) .*
        _nvfp4_decode_e4m3.(steps) .* experts.factors[expert]
    return transpose(reshape(weight, 16blocks, rows))
end

@inline function _inkling2_mxfp8_value(code::UInt8, scale::UInt8)
    magnitude = code & 0x7f
    magnitude == 0x7f && return NaN32
    value = _nvfp4_decode_e4m3(magnitude) * exp2(Float32(scale)-127f0)
    return (code & 0x80) == 0 ? value : -value
end

function _inkling2_dequantize(experts::_Inkling2MXFP8Experts, expert::Int, _shifts)
    packed = selectdim(experts.packed, 3, expert)
    scales = selectdim(experts.scales, 3, expert)
    blocks, rows = size(scales)
    weight = _inkling2_mxfp8_value.(reshape(packed, 32, blocks, rows), reshape(scales, 1, blocks, rows))
    return transpose(reshape(weight, 32blocks, rows))
end

function _inkling2_resident_moe end

function _inkling2_routes(model, layer, x)
    c = model.config.text
    scores = Array(_inkling2_sigmoid.(layer.router * x))
    bias = layer.router_bias
    adjusted = scores .+ Array(bias)
    columns = [Int[] for _ in 1:c.experts]
    factors = [Float32[] for _ in 1:c.experts]
    for token in axes(scores, 2)
        ids = partialsortperm(view(adjusted,:,token), 1:c.top_k; rev=true)
        normalization = c.route_scale / (sum(view(scores, ids, token)) + 1f-20)
        for expert in ids
            push!(columns[expert], token)
            push!(factors[expert], scores[expert,token] * normalization)
        end
    end
    return columns, factors
end

_inkling2_prefill_workspace(model, x) = nothing
_inkling2_forward_prefill_workspace(cache, x) = _inkling2_prefill_workspace(cache.model, x)
_inkling2_release_prefill_workspace!(::Nothing) = nothing

_inkling2_moe(model, layer, x, shifts, workspace) = _inkling2_moe(model, layer, x, shifts)

function _inkling2_moe(model, layer, x, shifts)
    c = model.config.text
    columns, factors = _inkling2_routes(model, layer, x)
    out = fill!(similar(x), 0f0)
    for expert in eachindex(columns)
        isempty(columns[expert]) && continue
        index = model.device(columns[expert])
        activation = _inkling2_dequantize(layer.gate_up, expert, shifts) * x[:,index]
        # The released w13 tensor interleaves gate and up projection rows.
        gate = view(activation, 1:2:size(activation,1), :)
        up = view(activation, 2:2:size(activation,1), :)
        hidden = _inkling2_softcap.(gate, c.gate_cap) .* _inkling2_sigmoid.(gate) .*
            _inkling2_softcap.(up, c.up_cap)
        update = _inkling2_dequantize(layer.down, expert, shifts) * hidden
        out[:,index] = out[:,index] .+ update .* reshape(model.device(factors[expert]), 1, :)
    end
    return out
end

function _inkling2_prepare_mix(blocks, partial)
    h, tokens = size(partial)
    stacked = _inkling2_rms(reshape(hcat(blocks..., partial), h, tokens, :), 1f-6)
    count = size(stacked, 3)
    if tokens == 1 || count == 1
        return reshape(stacked, h, count, tokens)
    end
    return permutedims(stacked, (1,3,2))
end

_inkling2_mix_member(result, index) = result[:,index,:]
_inkling2_loop_message_member(result, index) = _inkling2_mix_member(result, index)
_inkling2_layer_mix_member(result, index) = _inkling2_mix_member(result, index)

function _inkling2_mix_prepared(stacked, queries, flat=reshape(stacked, size(stacked, 1), :);
        select_member=_inkling2_mix_member)
    h, count, tokens = size(stacked)
    query_count = size(queries, 2)
    scores = transpose(queries) * flat
    scores = if query_count == 1 || count == 1
        reshape(scores, count, query_count, tokens)
    else
        permutedims(reshape(scores, query_count, count, tokens), (2,1,3))
    end
    weights = softmax(scores .* inv(sqrt(Float32(h))); dims=1)
    result = batched_mul(stacked, weights)
    query_count == 1 && return (reshape(result, h, tokens),)
    return ntuple(i -> select_member(result, i), query_count)
end

_inkling2_mix(blocks, partial, queries; select_member=_inkling2_mix_member) =
    _inkling2_mix_prepared(_inkling2_prepare_mix(blocks, partial), queries; select_member)

_inkling2_mix_workspace(x) = nothing
_inkling2_release_mix_workspace!(::Nothing) = nothing
_inkling2_mix(blocks, partial, queries, workspace; select_member=_inkling2_mix_member) =
    _inkling2_mix(blocks, partial, queries; select_member)

function _inkling2_gate_input(hidden, message, eps, normalized_hidden)
    normalized_hidden === nothing && (normalized_hidden = _inkling2_rms(hidden, eps))
    return vcat(normalized_hidden, _inkling2_rms(message, eps))
end

function _inkling2_gate(controller, hidden, message, eps, normalized_hidden=nothing)
    gate_hidden = controller.down * _inkling2_gate_input(hidden, message, eps, normalized_hidden)
    return (1f0 .- tanh.(controller.forget * gate_hidden)) .* hidden .+
        tanh.(controller.gain * gate_hidden) .* message
end

function _inkling2_layer(model, i, x, blocks, messages, visit, past, limit, shifts, workspace, scratch=(mix=nothing, attention=nothing))
    c = model.config.text
    layer = model.text.layers[i+1]
    sliding = c.sliding[i+1]
    partial = x
    inputs = layer.queries === nothing ? (x,) :
        _inkling2_mix(blocks, x, layer.queries, scratch.mix; select_member=_inkling2_layer_mix_member)
    inputs = sliding ? (inputs[1], inputs[1], inputs[1]) :
        layer.queries === nothing ? (x, x, x) : inputs
    if messages !== nothing
        if sliding
            normalized_input = _inkling2_rms(inputs[1], c.eps)
            inputs = ntuple(j -> _inkling2_gate(
                layer.controllers[j], inputs[j], messages[j], c.eps, normalized_input,
            ), 3)
        else
            inputs = ntuple(j -> _inkling2_gate(layer.controllers[j], inputs[j], messages[j], c.eps), 3)
        end
    end
    inputs = if sliding && messages === nothing
        normalized = _inkling2_rms(inputs[1], c.eps, layer.norm[1])
        (normalized, normalized, normalized)
    else
        ntuple(j -> _inkling2_rms(inputs[j], c.eps, layer.norm[sliding ? 1 : j]), 3)
    end
    attn, updated = _inkling2_text_attention(model, layer.attn, sliding, inputs, visit, past, limit, scratch.attention)
    attn, attn_tail = _inkling2_convolve(attn, visit === nothing ? nothing : visit.attn_tail, layer.attn_conv)
    if i % c.block == 0
        blocks = [blocks; [partial]]
        residual = attn
    else
        residual = partial .+ attn
    end
    hidden = only(_inkling2_mix(blocks, residual, layer.mlp_query, scratch.mix))
    if messages !== nothing
        hidden = _inkling2_gate(layer.controllers[4], hidden, messages[4], c.eps)
    end
    hidden = _inkling2_rms(hidden, c.eps, layer.mlp_norm)
    hidden = if layer.gate_up isa _Inkling2ResidentExperts
        _inkling2_resident_moe(model, layer, hidden)
    elseif model.text.expert_backend === :reference
        invoke(_inkling2_moe, Tuple{Any,Any,Any,Any}, model, layer, hidden, shifts)
    else
        _inkling2_moe(model, layer, hidden, shifts, workspace)
    end
    hidden, mlp_tail = _inkling2_convolve(hidden, visit === nothing ? nothing : visit.mlp_tail, layer.mlp_conv)
    return residual .+ hidden, blocks, merge(updated, (; attn_tail, mlp_tail))
end

function _inkling2_decoder(model, visits, past, limit, x, workspace)
    scratch = (mix=_inkling2_mix_workspace(x), attention=_inkling2_attention_workspace(x))
    try
        c = model.config.text
        recent = similar(visits)
        blocks = typeof(x)[]
        shifts = reshape(model.device(UInt8[0,4]), 2, 1, 1, 1)
        slot = 0
        for i in 0:c.core_start-1
            slot += 1
            x, blocks, recent[slot] = _inkling2_layer(model, i, x, blocks, nothing, visits[slot], past, limit, shifts, workspace, scratch)
        end
        pre_loop, pre_blocks = x, blocks
        for pass in 1:c.passes
            # A pass reads the same previous-pass states for every layer. Only
            # the query weights vary between its loop messages.
            previous_mix = pass == 1 ? nothing :
                _inkling2_prepare_mix(blocks[length(pre_blocks)+2:end], x)
            x, blocks = pre_loop, pre_blocks
            for i in c.core_start:c.core_end-1
                slot += 1
                message = previous_mix === nothing ? nothing :
                    _inkling2_mix_prepared(previous_mix, model.text.messages[i-c.core_start+1];
                        select_member=_inkling2_loop_message_member)
                x, blocks, recent[slot] = _inkling2_layer(model, i, x, blocks, message, visits[slot], past, limit, shifts, workspace, scratch)
            end
        end
        for i in c.core_end:c.layers-1
            slot += 1
            x, blocks, recent[slot] = _inkling2_layer(model, i, x, blocks, nothing, visits[slot], past, limit, shifts, workspace, scratch)
        end
        return _inkling2_rms(only(_inkling2_mix(blocks, x, model.text.output_query, scratch.mix)), c.eps, model.text.norm), recent
    finally
        _inkling2_release_attention_workspace!(scratch.attention)
        _inkling2_release_mix_workspace!(scratch.mix)
    end
end

"""
    inkling2_forward!(cache, ids; image_features=nothing, last_only=false)

Consume one or more one-based token IDs. Replace image placeholders with
precomputed features when supplied. Returns Float32 logits with vocabulary
on the first axis. A successful call advances all cache visits together.
"""
function inkling2_forward!(cache::Inkling2MiniCache, ids::AbstractVector;
        image_features=nothing, last_only::Bool=false)
    model = cache.model
    isempty(ids) && throw(ArgumentError("Inkling 2 requires at least one token"))
    length(ids) <= cache.capacity - cache.position || throw(ArgumentError("Inkling 2 cache capacity exceeded"))
    ids = _strict_host_int_array(ids, "Inkling 2 input token IDs")
    all(id -> 1 <= id <= model.config.text.output_vocab, ids) ||
        throw(ArgumentError("Inkling 2 input ID out of range"))
    positions = findall(==(model.config.image_id), ids)
    count = length(positions)
    if image_features !== nothing
        size(image_features) == (model.config.text.hidden, count) ||
            throw(DimensionMismatch("Inkling 2 image features must match the placeholder count"))
    end
    length(ids) == 1 && _inkling2_clear_prefill_experts!(cache)
    logits, visits = try
        _inkling2_forward_chunk(cache, ids, positions, image_features, last_only)
    catch error
        _inkling2_failed_prefill_experts!(cache.prefill_experts, error) || rethrow()
        _inkling2_forward_chunk(cache, ids, positions, image_features, last_only)
    end
    cache.visits = visits
    cache.position += length(ids)
    return logits
end

function _inkling2_forward_chunk(cache, ids, positions, image_features, last_only)
    model = cache.model
    x = _inkling2_rms(model.text.embedding[:,model.device(ids)], model.config.text.eps, model.text.embed_norm)
    image_features === nothing || (x[:,model.device(positions)] = image_features)
    workspace = _inkling2_forward_prefill_workspace(cache, x)
    hidden, visits = try
        _inkling2_decoder(model, cache.visits, cache.position, cache.capacity, x, workspace)
    finally
        _inkling2_release_prefill_workspace!(workspace)
    end
    last_only && (hidden = hidden[:,end:end])
    logits = _inkling2_softcap.(model.text.output * hidden, model.config.text.logit_cap)
    return logits, visits
end

const _INKLING2_PREFILL_CHUNK = 512

function _inkling2_generate(model, ids; features=nothing, max_new_tokens=128,
        prefill_chunk=_INKLING2_PREFILL_CHUNK, prefill_expert_cache_bytes=0,
        temperature=0f0, top_k=nothing, top_p=nothing, rng=default_rng())
    count = _strict_host_int(max_new_tokens, "Inkling 2 max_new_tokens")
    chunk = _strict_host_int(prefill_chunk, "Inkling 2 prefill_chunk")
    budget = _inkling2_prefill_expert_budget(prefill_expert_cache_bytes)
    count >= 0 && chunk > 0 || throw(ArgumentError("invalid Inkling 2 generation limits"))
    isempty(ids) && throw(ArgumentError("Inkling 2 requires at least one prompt token"))
    limit = model.config.text.max_context
    length(ids) <= limit && count <= limit - length(ids) ||
        throw(ArgumentError("Inkling 2 prompt and generation exceed model context"))
    count == 0 && return Int[]
    cache = Inkling2MiniCache(model; capacity=length(ids) + count,
        prefill_expert_cache_bytes=length(ids)-chunk >= 16 ? budget : 0)
    logits = nothing
    images_seen = 0
    try
        for start in 1:chunk:length(ids)
            tokens = ids[start:min(start+chunk-1, length(ids))]
            image_count = Base.count(==(model.config.image_id), tokens)
            image_chunk = features === nothing || image_count == 0 ? nothing :
                features[:,images_seen+1:images_seen+image_count]
            logits = inkling2_forward!(cache, tokens; image_features=image_chunk, last_only=true)
            images_seen += image_count
        end
    finally
        _inkling2_clear_prefill_experts!(cache)
    end
    generated = Int[]
    for step in 1:count
        id = _sample_token(vec(Array(logits)), rng; temperature, top_k, top_p)
        id == model.config.eos_id && break
        push!(generated, id)
        step == count && break
        logits = inkling2_forward!(cache, [id]; last_only=true)
    end
    return generated
end
