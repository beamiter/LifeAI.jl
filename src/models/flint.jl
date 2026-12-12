# Native Flint reference inference. Tensor names/layout match RecursiveSI/flint.
# Activations, attention scores and router scores use Float32 on CPU or CUDA.
using Random: default_rng

"""Incremental Flint KV cache. Token positions are zero-based internally."""
mutable struct FlintKVCache
    model::FlintConfig
    layers::Vector{Any}
    tokens::Int
end
FlintKVCache(model::FlintConfig) = FlintKVCache(model, Any[nothing for _ in 1:model.num_hidden_layers], 0)
function reset_flint_cache!(cache::FlintKVCache)
    fill!(cache.layers, nothing)
    cache.tokens = 0
    return cache
end

# Copy small host constants to the activation device without depending on CUDA.
function _flint_like(x, values)
    result = similar(x, Float32, size(values))
    copyto!(result, Float32.(values))
    return result
end

_flint_f32(x) = eltype(x) === Float32 ? x : Float32.(x)

_flint_dequantize(w::AbstractMatrix) = Float32.(w)
_flint_dequantize(w::Int8ChannelWeight) = Float32.(w.q) .* reshape(w.scale, :, 1)
function _flint_dequantize(w::Int4GroupWeight)
    rows, half = size(w.packed)
    groups = ((2 .* (1:half) .- 2) .÷ w.group) .+ 1
    scales = w.scale[:, groups]
    low = (Float32.(w.packed .& UInt8(15)) .- 8f0) .* scales
    high = (Float32.(w.packed .>> 4) .- 8f0) .* scales
    return reshape(cat(reshape(low, rows, 1, half), reshape(high, rows, 1, half); dims=2), rows, w.in_dim)
end
function _flint_linear(w, x)
    # Bound dequantization memory for the vocabulary projection and large MLPs.
    if w isa Union{Int8ChannelWeight,Int4GroupWeight,NVFP4Weight}
        out_dim = _flint_weight_shape(w)[1]
        result = similar(x, Float32, (out_dim, size(x, 2)))
        for first in 1:4096:out_dim
            rows = first:min(first + 4095, out_dim)
            result[rows, :] = _flint_dequantize(_quant_row_slice(w, rows)) * x
        end
        return result
    end
    return (eltype(w) === Float32 ? w : Float32.(w)) * x
end

# Intermediate model activations are checked at routing and final sampling.
# Keep internal decode GEMMs asynchronous instead of reading a finite flag
# back to the host for every expert projection. The public GEMM keeps checks.
_flint_linear(weight::AbstractNativeNVFP4Weight, x) = native_nvfp4_gemm(weight, x; check_finite=false)

_flint_linear_multi(weights::Tuple, x) = map(weight -> _flint_linear(weight, x), weights)
_flint_linear_multi(weights::NTuple{N,AbstractNativeNVFP4Weight}, x) where {N} =
    native_nvfp4_gemm_multi(weights, x; check_finite=false)

"""
    prepare_flint_nvfp4(bundle; grouped_decode=true, device_routing=false, kwargs...)

Prepare all CUDA NVFP4 projections for native FP4 GEMM. The returned bundle
shares floating-point parameters with the input. Native GEMM quantizes each
activation matrix too (W4A4), so results can differ from reference W4A16 mode.
For the released SM120 expert shapes, single-token decode groups FP4 projections
using native tensor-core instructions. `grouped_decode=false` keeps individual
cuBLASLt projections. `device_routing=true` also builds a read-only SM120
expert table for one-token forwards. Saving preserves the portable weights.
"""
function prepare_flint_nvfp4(bundle; on_progress=nothing, device_routing::Bool=false, kwargs...)
    device_routing && !get(kwargs, :grouped_decode, true) &&
        throw(ArgumentError("Flint device routing requires grouped decode"))
    parameters = Dict{String,Any}()
    total = length(bundle.parameters)
    for (index, (name, weight)) in enumerate(bundle.parameters)
        parameters[name] = weight isa NVFP4Weight ? prepare_nvfp4_gemm(weight; kwargs...) : weight
        on_progress === nothing || on_progress(name, index, total)
    end
    native = merge(bundle, (parameters=parameters, nvfp4_backend=:native,
        nvfp4_activation_scaling=get(kwargs,:activation_scaling,:global),
        nvfp4_portable_device=get(kwargs,:portable_device,:cuda)))
    return device_routing ? prepare_flint_device_routing(native) : native
end

_flint_device_parameters(model, parameters, probe) =
    throw(ArgumentError("Flint device routing requires prepared native NVFP4 weights on SM120"))

"""
    prepare_flint_device_routing(native)

Create a read-only parameter map for the 256-expert, top-six Flint geometry.
Single-token forwards select experts on the GPU and verify the selected IDs
once before committing any KV updates. Prefill uses the ordinary host router.
The returned bundle shares the original weight storage. Keep the weights
unchanged and open during use. Copying the map creates a plain dictionary
using host routing. The original bundle is unaffected.
"""
function prepare_flint_device_routing(native)
    probe = get(native.parameters, "model.layers.0.self_attn.q_proj.weight", nothing)
    params = _flint_device_parameters(native.model, native.parameters, probe)
    return merge(native, (parameters=params, nvfp4_device_routing=true))
end

"""Count logical native FP4 projections. `grouped_calls` counts projections
submitted as part of SM120 groups, not the number of GPU launches."""
function flint_native_fp4_stats(bundle)
    prepared_weights = native_calls = grouped_calls = prepared_weight_bytes = shared_workspace_bytes = 0
    gpu_weight_bytes = host_portable_weight_bytes = 0
    for weight in values(bundle.parameters)
        weight isa AbstractNativeNVFP4Weight || continue
        stats = native_nvfp4_stats(weight)
        prepared_weights += 1
        native_calls += Int(get(stats, :native_calls, 0))
        grouped_calls += Int(get(stats, :grouped_calls, 0))
        prepared_weight_bytes += Int(get(stats, :prepared_weight_bytes, 0))
        gpu_weight_bytes += Int(get(stats, :gpu_weight_bytes, 0))
        get(stats,:portable_device,:cuda) === :cpu &&
            (host_portable_weight_bytes += Int(get(stats,:portable_weight_bytes,0)))
        shared_workspace_bytes = max(shared_workspace_bytes, Int(get(stats, :workspace_bytes, 0)))
    end
    return (
        backend=iszero(prepared_weights) ? :reference : :cublaslt_nvfp4,
        prepared_weights=prepared_weights, native_calls=native_calls, grouped_calls=grouped_calls,
        prepared_weight_bytes=prepared_weight_bytes, shared_workspace_bytes=shared_workspace_bytes,
        gpu_weight_bytes=gpu_weight_bytes,host_portable_weight_bytes=host_portable_weight_bytes,
    )
end

function _flint_norm(x, w, epsilon)
    return x .* inv.(sqrt.(sum(abs2, x; dims=1) ./ size(x, 1) .+ Float32(epsilon))) .* reshape(_flint_f32(w), :, ntuple(_ -> 1, ndims(x)-1)...)
end

function _flint_rope(x, positions, theta)
    d = size(x, 1)
    half = d ÷ 2
    frequencies = Float32.(theta) .^ (-Float32.(0:half-1) .* (2f0 / d))
    angles = reshape(frequencies, half, 1) .* reshape(Float32.(positions), 1, :)
    cosine = reshape(_flint_like(x, cos.(angles)), half, 1, :)
    sine = reshape(_flint_like(x, sin.(angles)), half, 1, :)
    a, b = view(x, 1:half, :, :), view(x, half+1:d, :, :)
    return cat(a .* cosine .- b .* sine, b .* cosine .+ a .* sine; dims=1)
end

"""Grouped-query attention without one GEMM and softmax launch per query head."""
function _flint_attention_context(q, k, v, sinks, mask)
    d, heads, n = size(q)
    kvheads, key_tokens = size(k, 2), size(k, 3)
    group = heads ÷ kvheads
    # Fold the query heads sharing each KV head into the matrix columns. This
    # needs only kvheads GEMM batches and never duplicates the KV cache eightfold.
    grouped_q = n == 1 ? reshape(q, d, group, kvheads) :
        reshape(permutedims(reshape(q, d, group, kvheads, n), (1, 2, 4, 3)), d, group*n, kvheads)
    keys = permutedims(k, (3, 1, 2))
    scores = reshape(batched_mul(keys, grouped_q), key_tokens, group, n, kvheads)
    scores .*= inv(sqrt(Float32(d)))
    mask === nothing || (scores .+= reshape(mask, key_tokens, 1, n, 1))
    sink = reshape(_flint_f32(sinks), 1, group, 1, kvheads)
    maxima = max.(maximum(scores; dims=1), sink)
    weights = exp.(scores .- maxima)
    weights ./= sum(weights; dims=1) .+ exp.(sink .- maxima)
    context = batched_mul(permutedims(v, (1, 3, 2)), reshape(weights, key_tokens, group*n, kvheads))
    return n == 1 ? reshape(context, d, heads, 1) :
        reshape(permutedims(reshape(context, d, group, n, kvheads), (1, 2, 4, 3)), d, heads, n)
end

function _flint_attention_long(q, k, v, sinks, first_key_position, query_position, window;max_query_batch::Int=512, workspace=nothing)
    keys = first_key_position:first_key_position+size(k,3)-1
    queries = query_position:query_position+size(q,3)-1
    allowed = [kp <= qp && (window == 0 || kp > qp-window) for kp in keys, qp in queries]
    mask = all(allowed) ? nothing : _flint_like(q, ifelse.(allowed, 0f0, -Inf32))
    return _flint_attention_context(q,k,v,sinks,mask)
end

# Device extensions can append in reusable storage while preserving these
# logical views and positions. The reference keeps ordinary immutable records.
function _flint_kv_append_reference(k, v, past, position, window::Int; capacity_hint::Int=0)
    n = size(k, 3)
    first_position = position
    if past !== nothing
        k = cat(past.key, k; dims=3)
        v = cat(past.value, v; dims=3)
        first_position = past.first_position
    end
    keep = window > 0 ? min(size(k, 3), window-1) : size(k, 3)
    start = size(k, 3)-keep+1
    updated = keep == size(k, 3) ? (key=k, value=v, first_position=first_position) :
        (key=k[:, :, start:end], value=v[:, :, start:end], first_position=position+n-keep)
    return (key=k, value=v, first_position=first_position, updated=updated)
end
_flint_kv_append(k, v, past, position, window::Int; capacity_hint::Int=0) =
    _flint_kv_append_reference(k, v, past, position, window;capacity_hint)

# The CUDA implementation can reuse private projection storage within one
# forward. Other backends keep allocating their ordinary, independent results.
_flint_decode_workspace(model, parameters, x, position) = nothing
_flint_embed(table, ids) = permutedims(Float32.(table[ids, :]))

function _flint_residual_norm!(workspace, x, branch, weight, epsilon)
    residual = x .+ branch
    return residual, _flint_norm(residual, weight, epsilon)
end
_flint_attention_qkv(workspace, weights, x) = (_flint_linear_multi(weights, x), nothing)
_flint_attention_output(workspace, weight, x) = _flint_linear(weight, x)

function _flint_prepare_heads(input, weight, epsilon, positions, theta; reuse_input=false)
    normalized = _flint_norm(input, weight, epsilon)
    return positions === nothing ? normalized : _flint_rope(normalized, positions, theta)
end

function _flint_attention(model, parameters, prefix, x, layer, past, position; cache_capacity::Int=0, workspace=nothing)
    d, heads, kvheads = model.head_dim, model.num_attention_heads, model.num_key_value_heads
    n = size(x, 2)
    (q_projection, k_projection, v_projection), active = _flint_attention_qkv(workspace, (
        parameters[prefix * "q_proj.weight"], parameters[prefix * "k_proj.weight"],
        parameters[prefix * "v_proj.weight"]), x)
    local_attention = model.layer_types[layer] == "sliding_attention"
    positions = local_attention ? (position:position+n-1) : nothing
    q = _flint_prepare_heads(reshape(q_projection, d, heads, n), parameters[prefix * "q_norm.weight"],
        model.rms_norm_eps, positions, model.rope_theta; reuse_input=active !== nothing)
    k = _flint_prepare_heads(reshape(k_projection, d, kvheads, n), parameters[prefix * "k_norm.weight"],
        model.rms_norm_eps, positions, model.rope_theta; reuse_input=active !== nothing)
    v = reshape(v_projection, d, kvheads, n)
    window = local_attention ? model.sliding_window : 0
    appended = _flint_kv_append(k, v, past, position, window;capacity_hint=cache_capacity)
    k, v, first_position = appended.key, appended.value, appended.first_position
    sinks = parameters[prefix * "softmax_offset"]
    output = _flint_attention_long(q, k, v, sinks, first_position, position, window; workspace=active)
    projected = _flint_attention_output(active, parameters[prefix * "o_proj.weight"], reshape(output, d*heads, n))
    return projected, appended.updated
end

function _flint_mlp(parameters, prefix, x)
    gate, up = _flint_linear_multi((parameters[prefix * "gate_proj.weight"],
        parameters[prefix * "up_proj.weight"]), x)
    return _flint_linear(parameters[prefix * "down_proj.weight"], (gate ./ (1f0 .+ exp.(-gate))) .* up)
end

_flint_sample_token(logits, rng; kwargs...) = _sample_token(vec(Array(logits)), rng; kwargs...)

# Scan in ascending expert order and insert after equal Float32 sigmoid scores.
# This preserves the stable partialsortperm! order even when several distinct
# logits saturate to the same score. Only small k uses the insertion path.
function _flint_select_small!(ids, selected, logits, token)
    k = length(selected)
    count = 0
    @inbounds for expert in axes(logits, 1)
        score = 1f0 / (1f0 + exp(-logits[expert, token]))
        count == k && score <= selected[k] && continue
        count = min(count + 1, k)
        pos = count
        while pos > 1 && score > selected[pos-1]
            selected[pos] = selected[pos-1]
            ids[pos, token] = ids[pos-1, token]
            pos -= 1
        end
        selected[pos] = score
        ids[pos, token] = expert
    end
    return nothing
end

"""Sigmoid top-k routing. Returns one-based expert IDs and normalized scores."""
function flint_topk_routing(logits::AbstractMatrix, k::Integer; normalize::Bool=true)
    0 < k <= size(logits, 1) || throw(ArgumentError("invalid Flint expert top-k"))
    # Host routing is deliberate: the reference path dispatches only used experts.
    host_logits = Array(_flint_f32(logits))
    all(isfinite, host_logits) || throw(ArgumentError("Flint router logits must be finite"))
    ids = Matrix{Int}(undef, k, size(host_logits, 2))
    weights = Matrix{Float32}(undef, size(ids))
    selected = Vector{Float32}(undef, k)
    small = k <= 8
    scores = small ? nothing : 1f0 ./ (1f0 .+ exp.(-host_logits))
    order_buffer = small ? nothing : Vector{Int}(undef, size(host_logits, 1))
    for t in axes(host_logits, 2)
        if small
            _flint_select_small!(ids, selected, host_logits, t)
        else
            order = partialsortperm!(order_buffer, view(scores, :, t), 1:k; rev=true)
            ids[:, t] = order
            selected .= view(scores, order, t)
        end
        if normalize
            total = sum(selected)
            # Compute stable relative sigmoid scores for extreme negative logits.
            if total == 0f0
                selected .= view(host_logits, view(ids, :, t), t)
                top = maximum(selected)
                selected .= exp.(selected .- top)
                total = sum(selected)
            end
            selected ./= total
        end
        weights[:, t] = selected
    end
    return (expert_ids=ids, weights=weights)
end

function _flint_decode_projections(parameters, prefix, expert_ids)
    # The routed and shared experts all consume this same normalized token.
    # Keep the portable path for other weight types and unusually large top-k.
    length(expert_ids) <= 7 || return nothing
    prefixes = (map(expert -> prefix * "experts.$(expert-1).", Tuple(expert_ids))...,
        prefix * "shared_expert.")
    projections = map(prefixes) do expert_prefix
        (parameters[expert_prefix * "gate_proj.weight"],
            parameters[expert_prefix * "up_proj.weight"],
            parameters[expert_prefix * "down_proj.weight"])
    end
    all(weights -> all(weight -> weight isa AbstractNativeNVFP4Weight, weights), projections) ||
        return nothing
    return projections
end

function _flint_decode_experts_reference(projections, x, factors)
    shared_inputs = ntuple(2length(projections)) do index
        projections[cld(index,2)][isodd(index) ? 1 : 2]
    end
    gate_up = _flint_linear_multi(shared_inputs, x)
    values = ntuple(length(projections)) do index
        gate, up = gate_up[2index-1], gate_up[2index]
        _flint_linear(projections[index][3], (gate ./ (1f0 .+ exp.(-gate))) .* up)
    end
    return _flint_merge_decode_experts(last(values), Base.front(values), factors)
end

_flint_decode_experts(projections, x, factors; gate=nothing) =
    _flint_decode_experts_reference(projections, x, factors)

_flint_gate_workspace(model, workspace) = nothing
_flint_gate_logits(gate, weight, x) = _flint_linear(weight, x)

function _flint_merge_decode_experts(shared, values, factors)
    result = zero(shared)
    for index in eachindex(values)
        result .+= values[index] .* factors[index]
    end
    return result .+ shared
end

function _flint_feedforward(model, parameters, prefix, x, layer; gate=nothing)
    sparse = !(layer-1 in model.mlp_only_layers) && model.num_experts > 0 && layer % model.decoder_sparse_step == 0
    sparse || return _flint_mlp(parameters, prefix, x)
    logits = _flint_gate_logits(gate, parameters[prefix * "gate.weight"], x)
    routes = flint_topk_routing(logits, model.num_experts_per_tok; normalize=model.norm_topk_prob)
    if size(x, 2) == 1
        # Decode routes contain one column: every selected expert consumes the
        # same activation. Avoid gathering x, uploading one-element factors,
        # and gathering/scattering the sole result column for each expert.
        order = sortperm(vec(routes.expert_ids))
        projections = _flint_decode_projections(parameters, prefix, routes.expert_ids[order])
        if projections !== nothing
            factors = ntuple(index -> routes.weights[order[index]], length(order))
            return _flint_decode_experts(projections, x, factors; gate)
        end
        result = zero(x)
        for route in order
            expert = routes.expert_ids[route]
            values = _flint_mlp(parameters, prefix * "experts.$(expert-1).", x)
            result .+= values .* routes.weights[route]
        end
        return result .+ _flint_mlp(parameters, prefix * "shared_expert.", x)
    end
    return _flint_prefill_experts(parameters, prefix, x, routes, size(logits, 1))
end

_flint_prefill_experts(parameters, prefix, x, routes, experts) =
    _flint_prefill_experts_reference(parameters, prefix, x, routes, experts)

function _flint_prefill_experts_reference(parameters, prefix, x, routes, experts)
    result = zero(x)
    expert_columns = [Int[] for _ in 1:experts]
    expert_weights = [Float32[] for _ in 1:experts]
    for token in axes(routes.expert_ids, 2), route in axes(routes.expert_ids, 1)
        expert = routes.expert_ids[route, token]
        push!(expert_columns[expert], token)
        push!(expert_weights[expert], routes.weights[route, token])
    end
    for expert in eachindex(expert_columns)
        columns = expert_columns[expert]
        isempty(columns) && continue
        factors = _flint_like(x, reshape(expert_weights[expert], 1, :))
        values = _flint_mlp(parameters, prefix * "experts.$(expert-1).", x[:, columns]) .* factors
        result[:, columns] .+= values
    end
    return result .+ _flint_mlp(parameters, prefix * "shared_expert.", x)
end

"""
    hf_flint_forward(model, parameters, token_ids; cache=nothing, last_only=false,
                     cache_capacity=0, output_logits=true)

Native Float32 Flint reference inference with optional incremental KV caching.
`token_ids` is a nonempty vector of LifeAI's **one-based** IDs. Result is a
`(vocabulary, tokens)` logits matrix (one column if `last_only=true`). Parameters
may contain packed INT4/INT8 matrices. CPU and CUDA arrays are supported; the
reference CUDA path dequantizes only the current projection and routes on CPU.
`cache_capacity` reserves CUDA KV storage without extending the model limit.
`output_logits=false` updates the cache without computing an unused vocabulary
projection, as used by intermediate prefill chunks.
"""
function hf_flint_forward(model::FlintConfig, parameters, token_ids::AbstractVector{<:Integer}; cache::Union{Nothing,FlintKVCache}=nothing, last_only::Bool=false,cache_capacity::Integer=0,output_logits::Bool=true)
    isempty(token_ids) && throw(ArgumentError("Flint input must not be empty"))
    ids = Int.(collect(token_ids))
    eltype(token_ids) <: Bool && throw(ArgumentError("Flint token IDs cannot be Bool"))
    all(id -> 1 <= id <= model.vocab_size, ids) || throw(ArgumentError("Flint token IDs are out of range"))
    position = cache === nothing ? 0 : cache.tokens
    cache === nothing || cache.model === model || throw(ArgumentError("cache belongs to another Flint model"))
    position + length(ids) <= model.max_position_embeddings || throw(ArgumentError("Flint context limit exceeded"))
    !(cache_capacity isa Bool) && 0 <= cache_capacity <= model.max_position_embeddings ||
        throw(ArgumentError("invalid Flint KV reservation"))
    x = _flint_embed(parameters["model.embed_tokens.weight"], ids)
    workspace = length(ids) == 1 ? _flint_decode_workspace(model, parameters, x, position) : nothing
    x, updates = _flint_forward_layers(model, parameters, x, cache, position, Int(cache_capacity), workspace)
    if !output_logits
        if cache !== nothing
            cache.layers = updates
            cache.tokens += length(ids)
        end
        return nothing
    end
    last_only && size(x, 2) > 1 && (x = x[:, end:end])
    x = _flint_norm(x, parameters["model.norm.weight"], model.rms_norm_eps)
    head = model.tie_word_embeddings ? parameters["model.embed_tokens.weight"] : parameters["lm_head.weight"]
    logits = _flint_linear(head, x)
    if cache !== nothing
        cache.layers = updates
        cache.tokens += length(ids)
    end
    return logits
end

function _flint_forward_layers(model, parameters, x, cache, position, capacity, workspace)
    gate = _flint_gate_workspace(model, workspace)
    return _flint_run_layers(model, parameters, x, cache, position, capacity, workspace, gate)
end

function _flint_run_layers(model, parameters, x, cache, position, cache_capacity, workspace, gate)
    updates = Any[]
    normalized = _flint_norm(x, parameters["model.layers.0.input_layernorm.weight"], model.rms_norm_eps)
    for layer in 1:model.num_hidden_layers
        prefix = "model.layers.$(layer-1)."
        past = cache === nothing ? nothing : cache.layers[layer]
        attention, updated = _flint_attention(model, parameters, prefix * "self_attn.", normalized, layer, past, position; cache_capacity, workspace)
        x, normalized = _flint_residual_norm!(workspace, x, attention,
            parameters[prefix * "post_attention_layernorm.weight"], model.rms_norm_eps)
        branch = _flint_feedforward(model, parameters, prefix * "mlp.", normalized, layer; gate)
        if layer < model.num_hidden_layers
            # The next layer consumes the normalized sum immediately. The
            # final layer selects the requested columns before the head norm.
            x, normalized = _flint_residual_norm!(workspace, x, branch,
                parameters["model.layers.$(layer).input_layernorm.weight"], model.rms_norm_eps)
        else
            x = x .+ branch
        end
        push!(updates, updated)
    end
    return x, updates
end

_flint_validate_graph(model,parameters) =
    throw(ArgumentError("Flint CUDA graph generation requires prepared device routing and BF16 norms"))
function _flint_decode_graph end
function _flint_graph_step! end

"""
Generate one-based tokens with cached prefill/decode. Temperature zero is greedy.
`on_token(token_id)` is called immediately after each sampled token (including
EOS). Return `false` to stop early; callback exceptions propagate so disconnected
streaming clients can cancel before the next decode step.
Prefill is processed in bounded `prefill_chunk_size` batches. After each batch,
`on_prefill(processed,total)` reports progress; returning false cancels before
sampling. Its exceptions propagate to stop disconnected streaming requests.
With `cuda_graph=true`, use a private SM120 CUDA graph after prefill. This
requires BF16 norms and device routing. The first decoded input warms the
graph, and later steps replay it. Sampling and callbacks remain per-token.
"""
function generate_flint_tokens(bundle, prompt::AbstractVector{<:Integer}; max_new_tokens::Integer=128, temperature::Real=1f0, top_k=20, top_p=0.95f0, rng=default_rng(), eos_ids=bundle.model.eos_token_id .+ 1, on_token=nothing,prefill_chunk_size::Integer=4096,on_prefill=nothing,cuda_graph::Bool=false)
    max_new_tokens isa Bool && throw(ArgumentError("max_new_tokens cannot be Bool"))
    max_new_tokens >= 0 || throw(ArgumentError("max_new_tokens must be nonnegative"))
    !isempty(prompt) || throw(ArgumentError("Flint prompt must not be empty"))
    max_new_tokens <= bundle.model.max_position_embeddings-length(prompt) || throw(ArgumentError("requested Flint generation exceeds context limit"))
    !(prefill_chunk_size isa Bool) && prefill_chunk_size > 0 ||
        throw(ArgumentError("prefill_chunk_size must be positive"))
    eltype(prompt) <: Bool && throw(ArgumentError("Flint token IDs cannot be Bool"))
    all(id -> 1 <= id <= bundle.model.vocab_size,prompt) ||
        throw(ArgumentError("Flint token IDs are out of range"))
    generated = Int[]
    max_new_tokens == 0 && return generated
    # Reject unsupported configurations before publishing any progress or
    # sampled output. Keep allocation and capture lazy for early cancellation.
    cuda_graph && max_new_tokens > 1 && _flint_validate_graph(bundle.model,bundle.parameters)
    cache = FlintKVCache(bundle.model)
    capacity = length(prompt)+Int(max_new_tokens)
    logits = nothing
    chunk_size = Int(min(prefill_chunk_size,length(prompt)))
    for first in 1:chunk_size:length(prompt)
        last = min(length(prompt),first+chunk_size-1)
        logits = hf_flint_forward(bundle.model,bundle.parameters,prompt[first:last];cache,
            last_only=true,cache_capacity=capacity,output_logits=(last == length(prompt)))
        on_prefill === nothing || on_prefill(last,length(prompt)) !== false || return generated
    end
    graph = nothing
    for step in 1:max_new_tokens
        token = _flint_sample_token(logits, rng; temperature, top_k, top_p)
        push!(generated, token)
        on_token === nothing || on_token(token) !== false || break
        (token in eos_ids || step == max_new_tokens) && break
        # A cancelled or completed request never allocates a replay cache.
        if cuda_graph && graph === nothing
            graph = _flint_decode_graph(bundle.model,bundle.parameters,cache,capacity)
        end
        logits = cuda_graph ? _flint_graph_step!(graph,token) :
            hf_flint_forward(bundle.model, bundle.parameters, [token]; cache, last_only=true,cache_capacity=capacity)
    end
    return generated
end

"""
Generate from a raw prompt or Flint chat messages. Pass `tools` with chat
messages to render tool signatures and return parsed content, reasoning and
tool calls alongside the raw generated text and token IDs.
"""
function generate_flint(bundle, tokenizer, prompt; tools=nothing, kwargs...)
    text = if prompt isa AbstractString
        tools === nothing || throw(ArgumentError("Flint tool schemas require chat messages"))
        String(prompt)
    elseif tools === nothing
        apply_flint_chat_template(tokenizer, prompt)
    else
        apply_flint_chat_template(tokenizer, prompt; tools)
    end
    ids = encode(tokenizer, text)
    output = generate_flint_tokens(bundle, ids; kwargs...)
    result = (text=decode(tokenizer, output; skip_special_tokens=true, errors=:replace), token_ids=output)
    tools === nothing && return result
    parsed = parse_flint_response(result.text; tools)
    return (; result..., parsed.content, parsed.reasoning_content, tool_calls=parsed.calls,
        invalid_tool_blocks=parsed.invalid_blocks)
end
