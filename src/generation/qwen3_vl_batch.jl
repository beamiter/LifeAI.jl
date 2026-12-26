# Treat a (sequence, batch) visual mask in column-major order as one long
# sequence for scatter only. This preserves the order of images within chats.
function _qwen3_vl_batch_visual(x, features, mask, layer)
    flat = reshape(x, size(x, 1), :, 1)
    # Raw chats already went through a single vision pass in scatter order.
    # Only token-level callers can supply separately allocated features.
    matrix(f) = layer == 0 ? f.visual_embeddings : f.deepstack[layer]
    values = length(features) == 1 ? matrix(only(features)) :
        reduce(hcat, [matrix(f) for f in features])
    if layer == 0
        flat = _qwen3_vl_replace_visual_embeddings(flat, values, mask)
    else
        flat = _qwen3_vl_add_deepstack(flat, values, mask)
    end
    return reshape(flat, size(x))
end

function _qwen3_vl_batch_mask(reference, valid, sequence)
    keys, batch = size(valid)
    T = eltype(reference)
    blocked = T === BFloat16 ? _BF16_MASK_MIN : -floatmax(Float32)
    mask = zeros(T, sequence, keys, batch)
    for b in 1:batch, k in 1:keys, q in 1:sequence
        pos = keys - sequence + q
        # Give inactive queries a finite diagonal. No live query can
        # attend to a padding key or to a finished sequence's filler.
        if valid[pos, b] ? (!valid[k, b] || k > pos) : k != pos
            mask[q, k, b] = blocked
        end
    end
    return _bf16a_device_mover(reference)(mask)
end

"""
    init_qwen3_vl_batch_static_kv_cache(parameters; capacity, batch_size)

Reserve `batch_size` columns of `capacity` tokens each on the embedding device.
Pass this object as `cache` to either batch generator. It can be reused for
smaller batches. A successful generation starts a new logical prefix. Results
borrow K/V storage until the next use or reset. Use one cache per active call.
"""
function init_qwen3_vl_batch_static_kv_cache(parameters; capacity::Integer, batch_size::Integer)
    width = _qwen3_vl_positive_host_int(capacity, "capacity")
    batch = _qwen3_vl_positive_host_int(batch_size, "batch_size")
    layers = _qwen3_vl_allocate_static_layers(parameters, width, batch)
    return Qwen3VLBatchStaticKVCache(layers, width, batch)
end

"""Fixed batch K/V storage. `position` counts physical positions including left padding."""
mutable struct Qwen3VLBatchStaticKVCache{L}
    const layers::L
    const capacity::Int
    const batch_size::Int
    position::Int
    active_batch_size::Int

    function Qwen3VLBatchStaticKVCache(layers::Tuple, capacity::Int, batch_size::Int)
        _validate_qwen3_vl_static_cache_layers(layers, batch_size, capacity)
        return new{typeof(layers)}(layers, capacity, batch_size, 0, 0)
    end
end

Base.length(cache::Qwen3VLBatchStaticKVCache) = cache.position
Base.isempty(cache::Qwen3VLBatchStaticKVCache) = iszero(cache.position)

function reset_qwen3_vl_static_kv_cache!(cache::Qwen3VLBatchStaticKVCache; clear::Bool=false)
    if clear
        for layer in cache.layers
            fill!(layer.keys, zero(eltype(layer.keys)))
            fill!(layer.values, zero(eltype(layer.values)))
        end
    end
    cache.position = 0
    cache.active_batch_size = 0
    return cache
end

function _qwen3_vl_batch_capacity(parameters, cache, static_capacity, batch)
    if cache isa Qwen3VLBatchStaticKVCache
        static_capacity === nothing || throw(ArgumentError(
            "static_capacity cannot be combined with an existing batch cache"))
        batch <= cache.batch_size || throw(ArgumentError("batch exceeds cache column count"))
        dimensions = _qwen3_vl_static_cache_dimensions(parameters.spec)
        length(cache.layers) == dimensions.num_layers ||
            throw(DimensionMismatch("batch cache layer count does not match the decoder"))
        _validate_qwen3_vl_static_cache_layers(cache.layers, cache.batch_size, cache.capacity)
        _qwen3_vl_check_static_storage(parameters, dimensions, cache)
        capacity = cache.capacity
    elseif cache === :static
        static_capacity === nothing && return nothing
        capacity = _qwen3_vl_positive_host_int(static_capacity, "static_capacity")
    elseif cache === :dynamic
        static_capacity === nothing || throw(ArgumentError("static_capacity requires cache=:static"))
        return nothing
    else
        throw(ArgumentError("cache must be :dynamic, :static, or a Qwen3VLBatchStaticKVCache"))
    end
    capacity <= parameters.spec.max_position_embeddings ||
        throw(ArgumentError("batch cache capacity exceeds the decoder context"))
    return capacity
end

# Resolve and own every set before vision, RNG draws or a reusable cache reset.
# Entries inheriting the shared set can safely reuse it throughout generation.
function _qwen3_vl_batch_stop_ids(parameters, batch, stop_token_ids, overrides)
    shared = _qwen3_vl_generation_stop_ids(parameters, stop_token_ids)
    stops = fill(convert(Set{Int}, shared), batch)
    overrides === nothing && return stops
    overrides isa AbstractVector && length(overrides) == batch || throw(ArgumentError(
        "stop_token_ids_by_request must be a vector with one entry per batch column"))
    for (b, ids) in enumerate(overrides)
        ids === nothing && continue
        ids isa Union{AbstractVector,Tuple,AbstractSet} || throw(ArgumentError(
            "stop_token_ids_by_request[$b] must be a vector, tuple, set or nothing"))
        stops[b] = _qwen3_vl_generation_stop_ids(parameters, ids)
    end
    return stops
end

function _qwen3_vl_batch_policies(vocab_size, batch, overrides; strategy, temperature, top_k,
    top_p, min_p, repetition_penalty, presence_penalty, frequency_penalty, repetition_window,
    penalize_prompt, top_logprobs, allowed_token_ids, allowed_token_sequences, logit_bias)
    shared_tokens = _hf_token_policy(vocab_size; allowed_token_ids, allowed_token_sequences, logit_bias)
    shared = _qwen3_vl_sampling_policy(vocab_size; strategy, temperature, top_k, top_p, min_p,
        repetition_penalty, presence_penalty, frequency_penalty, repetition_window,
        penalize_prompt, top_logprobs, token_policy=shared_tokens)
    overrides === nothing && return fill(shared, batch)
    overrides isa AbstractVector && length(overrides) == batch || throw(ArgumentError(
        "sampling_by_request must be a vector with one entry per batch column"))
    return map(enumerate(overrides)) do (b, entry)
        entry === nothing && return shared
        allowed = (:strategy, :temperature, :top_k, :top_p, :min_p, :repetition_penalty,
                   :presence_penalty, :frequency_penalty, :repetition_window, :penalize_prompt,
                   :top_logprobs, :allowed_token_ids, :allowed_token_sequences, :logit_bias)
        entry isa NamedTuple && all(k -> k in allowed, keys(entry)) || throw(ArgumentError(
            "sampling_by_request[$b] must be nothing or a named tuple with keys in $allowed"))
        # Reuse the owned snapshot when only unrelated settings change.
        token_policy = if haskey(entry, :allowed_token_ids) ||
                          haskey(entry, :allowed_token_sequences) || haskey(entry, :logit_bias)
            inherited = haskey(entry, :allowed_token_sequences) ? nothing :
                shared_tokens.allowed_token_sequences
            _hf_token_policy(vocab_size, inherited;
                allowed_token_ids=get(entry, :allowed_token_ids, shared_tokens.allowed_token_ids),
                allowed_token_sequences=get(entry, :allowed_token_sequences, nothing),
                logit_bias=get(entry, :logit_bias, shared_tokens.logit_bias))
        else
            shared_tokens
        end
        # Switching to greedy drops inherited sampling filters, but never silently
        # discards a sampling option explicitly supplied for a greedy column.
        mode = get(entry, :strategy, strategy)
        inherit = mode === :sample
        _qwen3_vl_sampling_policy(vocab_size; strategy=mode, token_policy,
            temperature=get(entry, :temperature, inherit ? shared.temperature : nothing),
            top_k=get(entry, :top_k, inherit ? shared.top_k : nothing),
            top_p=get(entry, :top_p, inherit ? shared.top_p : nothing),
            min_p=get(entry, :min_p, inherit ? shared.min_p : nothing),
            top_logprobs=get(entry, :top_logprobs, shared.top_logprobs),
            repetition_penalty=get(entry, :repetition_penalty, shared.repetition.penalty),
            presence_penalty=get(entry, :presence_penalty, shared.repetition.presence_penalty),
            frequency_penalty=get(entry, :frequency_penalty, shared.repetition.frequency_penalty),
            repetition_window=get(entry, :repetition_window, shared.repetition.window),
            penalize_prompt=get(entry, :penalize_prompt, shared.repetition.penalize_prompt))
    end
end

function _qwen3_vl_batch_options(parameters, batch, max_new_tokens, max_prefill_tokens,
    pad_token_id, stop_token_ids, cache, static_capacity, strategy, temperature, top_k,
    top_p, sample_uniforms, capture_distribution;
    min_p, repetition_penalty, presence_penalty, frequency_penalty, repetition_window,
    penalize_prompt, top_logprobs, allowed_token_ids, allowed_token_sequences, logit_bias,
    stop_token_ids_by_request=nothing, sampling_by_request=nothing, on_token=nothing)
    on_token === nothing || applicable(on_token, 1, 1) || throw(ArgumentError(
        "on_token must accept two integers: column and token_id"))
    spec = _qwen3_vl_cache_spec(parameters)
    budgets = if max_new_tokens isa AbstractVector
        length(max_new_tokens) == batch ||
            throw(ArgumentError("max_new_tokens must contain one value per batch column"))
        _strict_host_int_array(max_new_tokens, "max_new_tokens")
    else
        fill(_strict_host_int(max_new_tokens, "max_new_tokens"), batch)
    end
    all(>=(0), budgets) || throw(ArgumentError("max_new_tokens must be non-negative"))
    requested = maximum(budgets)
    limit = _qwen3_vl_positive_host_int(max_prefill_tokens, "max_prefill_tokens")
    pad = _qwen3_vl_positive_host_int(pad_token_id, "pad_token_id")
    pad <= spec.vocab_size || throw(ArgumentError("pad token outside vocabulary"))
    size(parameters.embedding) == (spec.hidden_size, spec.vocab_size) ||
        throw(DimensionMismatch("Qwen3-VL embedding does not match the decoder"))
    length(parameters.blocks) == spec.num_hidden_layers ||
        throw(DimensionMismatch("Qwen3-VL decoder parameter layer count is invalid"))
    stops = _qwen3_vl_batch_stop_ids(parameters, batch, stop_token_ids, stop_token_ids_by_request)
    capacity = _qwen3_vl_batch_capacity(parameters, cache, static_capacity, batch)
    if sample_uniforms !== nothing
        sample_uniforms isa AbstractMatrix && size(sample_uniforms) == (requested, batch) ||
            throw(ArgumentError("sample_uniforms must have shape (largest token budget, batch_size)"))
    end
    policies = _qwen3_vl_batch_policies(spec.vocab_size, batch, sampling_by_request;
        strategy, temperature, top_k, top_p, min_p, repetition_penalty, presence_penalty,
        frequency_penalty, repetition_window, penalize_prompt, top_logprobs,
        allowed_token_ids, allowed_token_sequences, logit_bias)
    # Columns may share a candidate trie but advance along different paths.
    cursors = [_hf_sequence_cursor(policies[b].token_policy, budgets[b], stops[b]) for b in 1:batch]
    has_sampling = any(p -> p.strategy === :sample, policies)
    uniforms = _qwen3_vl_generation_draws(requested,
        sample_uniforms === nothing ? nothing : vec(sample_uniforms),
        capture_distribution, has_sampling)
    draws = uniforms === nothing ? nothing : reshape(uniforms, requested, batch)
    return (; requested, budgets, limit, pad, stops, cache, capacity, policies, cursors,
            has_sampling, draws, capture_distribution, on_token)
end

function _qwen3_vl_batch_context(spec, width, options)
    width <= options.limit || throw(ArgumentError("batch prefill exceeds max_prefill_tokens"))
    required = _qwen3_vl_generation_limits(spec, width, options.requested)
    options.capacity === nothing || required <= options.capacity ||
        throw(ArgumentError("batch static cache is smaller than the processed generation context"))
    return required
end

# Project only the active batch columns. No K/V payload is copied here.
function _qwen3_vl_batch_layers(cache, batch)
    batch == cache.batch_size && return cache.layers
    return map(cache.layers) do layer
        Qwen3VLStaticLayerKVCache(view(layer.keys, :, :, :, 1:batch),
                                 view(layer.values, :, :, :, 1:batch))
    end
end

"""
    generate_hf_qwen3_vl_batch_tokens(parameters, requests; max_new_tokens=32,
        stop_token_ids=nothing, stop_token_ids_by_request=nothing,
        capture_logits=false, top_logprobs=nothing, pad_token_id=1,
        max_prefill_tokens=2048, cache=:dynamic, static_capacity=nothing,
        strategy=:greedy, temperature=nothing, top_k=nothing, top_p=nothing, min_p=nothing,
        repetition_penalty=1, presence_penalty=0, frequency_penalty=0,
        repetition_window=nothing, penalize_prompt=true,
        allowed_token_ids=nothing, allowed_token_sequences=nothing, logit_bias=nothing,
        sampling_by_request=nothing, rng=default_rng(), sample_uniforms=nothing,
        capture_distribution=false, on_token=nothing)

Each named tuple contains unpadded `input_ids` and `rope_layout`, optionally
`vision_features` and `allow_video`. Token IDs are one-based. `max_new_tokens`
is a nonnegative integer or a vector of budgets in request order. Each cache
column must fit the longest prompt plus the largest budget minus one (at
least the prompt width). A zero budget keeps the prompt in `attention_mask`
but requires no vision features and has no valid positions in `cache_mask`.
Use `cache=:static` to allocate once, or pass a `Qwen3VLBatchStaticKVCache`.
The returned `cache_layers` cover only the current physical prefix and borrow
static storage. `cache_mask` excludes padding and inactive positions.

`stop_token_ids` applies to all columns by default. Pass a vector such as
`stop_token_ids_by_request=[[2, 3], nothing, Int[]]` to replace that set per
column. Entries are vectors, tuples or sets of one-based token IDs. An empty
collection disables early stopping. `nothing` inherits the shared IDs, which
default to checkpoint EOS and BOS when available. The stop token is included
in the output and sets `stop_reason=:eos`, even on the last allowed step.

Use `sampling_by_request` to override the shared settings in input order, e.g.
`[nothing, (; strategy=:sample, top_k=8), (; strategy=:greedy)]`. Each named
tuple inherits omitted settings. Switching to greedy drops inherited temperature,
top-k, top-p and min-p but retains repetition settings. Use `(; min_p=nothing)`
to disable a shared minimum probability ratio. To disable all penalties
for one column, pass `(; repetition_penalty=1, presence_penalty=0,
frequency_penalty=0)`. The three penalties share that column's history,
excluding batch padding.

Both strategies inherit `allowed_token_ids`, `allowed_token_sequences` and
`logit_bias` independently. A shared or per-column `allowed_token_sequences`
can be a reusable [`HFCandidateSet`](@ref). Each column follows its own
sequence and may finish early with `:sequence`. To replace shared sequences with an ID list
for one column, use `(; allowed_token_sequences=nothing, allowed_token_ids=[2, 5])`.
All controls use one-based IDs as in [`generate_hf_qwen3_vl_tokens`](@ref).
Only sampled columns record a distribution when `capture_distribution=true`.
Both strategies accept `top_logprobs` as in [`generate_hf_text`](@ref). An explicit
`(; top_logprobs=nothing)` disables the shared setting for one column.

If any column uses sampling, supply a (largest budget, batch) matrix of draws
in [0,1) for replay. Otherwise the RNG supplies one draw per column at each
step, including greedy, zero-budget and finished columns. This keeps the
remaining draws stable when a neighbor changes strategy or stops early.
All-greedy batches consume no randomness and reject sampling-only options.

`on_token(column, token_id)` receives each selected token, including EOS, in
step order and then input order. Both arguments are one-based. Return `:stop`
to finish just this column with `stop_reason=:callback`, retaining the token.
EOS takes precedence. Callback exceptions abort the batch and leave the static
cache logically empty. Do not reuse the cache in the callback.
"""
function generate_hf_qwen3_vl_batch_tokens(parameters, requests::AbstractVector;
    max_new_tokens=32, stop_token_ids=nothing, stop_token_ids_by_request=nothing,
    capture_logits::Bool=false, top_logprobs=nothing,
    pad_token_id=1, max_prefill_tokens=2048, cache=:dynamic, static_capacity=nothing,
    strategy::Symbol=:greedy, temperature=nothing, top_k=nothing, top_p=nothing, min_p=nothing,
    repetition_penalty=1f0, presence_penalty=0f0, frequency_penalty=0f0,
    repetition_window=nothing, penalize_prompt=true,
    allowed_token_ids=nothing, allowed_token_sequences=nothing, logit_bias=nothing,
    sampling_by_request=nothing, on_token=nothing,
    rng::AbstractRNG=default_rng(), sample_uniforms=nothing, capture_distribution::Bool=false)
    isempty(requests) && throw(ArgumentError("batch must contain at least one request"))
    Base.require_one_based_indexing(requests)
    options = _qwen3_vl_batch_options(parameters, length(requests), max_new_tokens,
        max_prefill_tokens, pad_token_id, stop_token_ids, cache, static_capacity, strategy,
        temperature, top_k, top_p, sample_uniforms, capture_distribution;
        min_p, stop_token_ids_by_request, sampling_by_request, on_token,
        repetition_penalty, presence_penalty, frequency_penalty, repetition_window,
        penalize_prompt, top_logprobs, allowed_token_ids, allowed_token_sequences, logit_bias)
    return _qwen3_vl_run_batch(parameters, requests, options, rng, capture_logits)
end

function _qwen3_vl_run_batch(parameters, requests, options, rng, capture_logits;
                             merged_features=nothing, stream=nothing)
    (; requested, budgets, pad, stops, cache, capacity, policies, cursors,
       has_sampling, draws, capture_distribution, on_token) = options
    spec = parameters.spec
    prompts = Matrix{Int}[]
    features = merged_features === nothing ? Any[] : (merged_features,)
    for (request, budget) in zip(requests, budgets)
        request isa NamedTuple && haskey(request, :input_ids) && haskey(request, :rope_layout) ||
            throw(ArgumentError("each batch request must contain input_ids and rope_layout"))
        ids = _qwen3_vl_token_matrix(request.input_ids)
        layout = request.rope_layout
        layout isa Qwen3VLRopeLayout || throw(ArgumentError("invalid rope_layout"))
        all(layout.attention_mask) || throw(ArgumentError("batch requests must contain unpadded prompts"))
        feature = get(request, :vision_features, nothing)
        _qwen3_vl_generation_prompt_contract(parameters, ids, layout, feature, budget;
            allow_video=get(request, :allow_video, false))
        push!(prompts, ids)
        if merged_features === nothing && budget > 0 && feature !== nothing
            push!(features, feature)
        end
    end
    lengths = [size(ids, 1) for ids in prompts]
    width, batch = maximum(lengths), length(requests)
    required = _qwen3_vl_batch_context(spec, width, options)
    tokens = fill(pad, width, batch)
    original_mask = falses(width, batch)
    positions = zeros(Int, 3, width, batch)
    # Snapshot the validated decode offsets before invoking user callbacks.
    rope_deltas = Int[only(r.rope_layout.rope_deltas) for r in requests]
    visual = falses(width, batch)
    active = budgets .> 0
    # Columns sample in sequence and can share scratch, while histories stay independent.
    workspace = has_sampling ? _SamplingWorkspace() : nothing
    histories = [active[b] ? _hf_repetition_history(policies[b].repetition, prompts[b]) :
                  nothing for b in 1:batch]
    for b in 1:batch
        offset = width - lengths[b]
        original_mask[(offset + 1):end, b] .= true
        active[b] || continue
        tokens[(offset + 1):end, b] .= vec(prompts[b])
        positions[:, (offset + 1):end, b] .= requests[b].rope_layout.position_ids[:, :, 1]
        visual[(offset + 1):end, b] .= requests[b].rope_layout.visual_mask[:, 1]
    end
    flat_mask = reshape(visual, :, 1)
    valid = all(active) ? original_mask : original_mask .& reshape(active, 1, batch)
    generated = [Int[] for _ in 1:batch]
    traces = [NamedTuple[] for _ in 1:batch]
    reasons = fill(:length, batch)
    # Delay logical reset until the entire new request has passed preflight.
    # On an execution failure a partly written prefix must never appear valid.
    static = if cache === :static
        init_qwen3_vl_batch_static_kv_cache(parameters;
            capacity=something(capacity, required), batch_size=batch)
    elseif cache isa Qwen3VLBatchStaticKVCache
        cache
    end
    if static === nothing || requested == 0
        caches = LayerKVCache[LayerKVCache() for _ in 1:spec.num_hidden_layers]
    else
        caches = _qwen3_vl_batch_layers(static, batch)
    end
    static === nothing || reset_qwen3_vl_static_kv_cache!(static)
    position = 0
    host = cpu_device()
    for step in 1:requested
        sequence = size(tokens, 1)
        x = reshape(gather(parameters.embedding, tokens), spec.hidden_size, sequence, batch)
        if step == 1 && !isempty(features)
            x = _qwen3_vl_batch_visual(x, features, flat_mask, 0)
        end
        cosines, sines = _qwen3_vl_text_mrope(spec, parameters.embedding, positions)
        device_mask = _qwen3_vl_batch_mask(parameters.embedding, valid, sequence)
        for layer in 1:spec.num_hidden_layers
            if static === nothing
                x, caches[layer] = _qwen3_vl_cache_block(spec, parameters.blocks[layer], x,
                    cosines, sines, device_mask, caches[layer])
            else
                x, _ = _qwen3_vl_static_cache_block!(spec, parameters.blocks[layer], x,
                    cosines, sines, device_mask, caches[layer], position + 1)
            end
            if step == 1 && layer <= 3 && !isempty(features)
                x = _qwen3_vl_batch_visual(x, features, flat_mask, layer)
            end
        end
        position += sequence
        hidden = _qwen3_vl_text_rmsnorm(x[:, end:end, :], parameters.final_norm, spec.rms_norm_eps)
        logits = host(_qwen3_vl_project_tied(parameters.embedding, hidden))
        next_tokens = fill(pad, 1, batch)
        for b in 1:batch
            # Reserve a fixed draw slot even for greedy and inactive columns.
            uniform = if has_sampling
                draws === nothing ? rand(rng, Float32) : draws[step, b]
            end
            active[b] || continue
            sampling = policies[b]
            token_policy = _hf_step_policy(sampling.token_policy, cursors[b])
            column = view(logits, :, :, b:b)
            token, trace = if sampling.strategy === :greedy
                _hf_greedy_choice(column, identity, capture_logits;
                    repetition=histories[b], top_logprobs=sampling.top_logprobs,
                    token_policy)
            else
                _hf_sample_choice(column, identity, rng;
                    temperature=sampling.temperature, top_k=sampling.top_k,
                    top_p=sampling.top_p, min_p=sampling.min_p, sample_uniform=uniform,
                    repetition=histories[b], top_logprobs=sampling.top_logprobs,
                    token_policy, workspace,
                    capture_logits, capture_distribution)
            end
            push!(generated[b], token)
            push!(traces[b], merge((; step), trace))
            next_tokens[1, b] = token
            reason = _qwen3_vl_token_stop_reason(token, stops[b], on_token, static,
                                                  stream, step == budgets[b], cursors[b], b)
            if reason !== nothing
                active[b] = false
                reasons[b] = reason
            elseif step == budgets[b]
                active[b] = false
            end
        end
        (step == requested || !any(active)) && break
        tokens = next_tokens
        valid = vcat(valid, reshape(copy(active), 1, batch))
        positions = zeros(Int, 3, 1, batch)
        for b in 1:batch
            active[b] || continue
            positions[:, 1, b] .= lengths[b] + step - 1 + rope_deltas[b]
        end
    end
    results = map(1:batch) do b
        prompt_ids = vec(copy(prompts[b]))
        (; prompt_ids, generated_ids=generated[b], token_ids=vcat(prompt_ids, generated[b]),
            stop_reason=reasons[b], strategy=policies[b].strategy, trace=Tuple(traces[b]))
    end
    layers = if static === nothing || position == 0
        Tuple(caches)
    else
        prefix = map(caches) do layer
            LayerKVCache(view(layer.keys, :, :, 1:position, :),
                         view(layer.values, :, :, 1:position, :))
        end
        static.position = position
        static.active_batch_size = batch
        prefix
    end
    return (; results, attention_mask=original_mask, prompt_lengths=lengths,
        cache_layers=layers, cache_mask=requested == 0 ? falses(0, batch) : valid,
        batch_size=batch, cache=static, cache_mode=static === nothing ? :dynamic : :static)
end
