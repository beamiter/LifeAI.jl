using MLDataDevices: cpu_device, get_device
using Random: AbstractRNG, default_rng

struct _LayerKVCacheValidated end
const _LAYER_KV_CACHE_VALIDATED = _LayerKVCacheValidated()

"""
    LayerKVCache(keys, values)

Cached key and value tensors for one Transformer layer.

Both tensors use the layout:

    (head_dim, num_kv_heads, cached_tokens, batch)

Under GQA `num_kv_heads < num_heads`, so the cache is proportionally smaller
than the query-head count suggests.

An empty cache stores `nothing` for both tensors. The first prefill call adopts
its element type and device from the projected keys and values.
"""
struct LayerKVCache{K,V}
    keys::K
    values::V

    function LayerKVCache(
        ::_LayerKVCacheValidated,
        keys::K,
        values::V,
    ) where {K,V}
        return new{K,V}(keys, values)
    end
end

LayerKVCache(::Nothing, ::Nothing) =
    LayerKVCache(_LAYER_KV_CACHE_VALIDATED, nothing, nothing)

function _validate_layer_kv_arrays(keys::AbstractArray, values::AbstractArray)
    ndims(keys) == 4 && ndims(values) == 4 || throw(DimensionMismatch(
        "layer KV cache keys and values must be four-dimensional",
    ))
    axes(keys, 1) == Base.OneTo(size(keys, 1)) &&
        axes(keys, 2) == Base.OneTo(size(keys, 2)) &&
        axes(keys, 3) == Base.OneTo(size(keys, 3)) &&
        axes(keys, 4) == Base.OneTo(size(keys, 4)) || throw(ArgumentError(
            "layer KV cache keys must use one-based axes",
        ))
    axes(values, 1) == Base.OneTo(size(values, 1)) &&
        axes(values, 2) == Base.OneTo(size(values, 2)) &&
        axes(values, 3) == Base.OneTo(size(values, 3)) &&
        axes(values, 4) == Base.OneTo(size(values, 4)) || throw(ArgumentError(
            "layer KV cache values must use one-based axes",
        ))
    size(keys, 1) > 0 &&
        size(keys, 2) > 0 &&
        size(keys, 3) > 0 &&
        size(keys, 4) > 0 || throw(ArgumentError(
            "layer KV cache dimensions must be positive",
        ))
    size(values, 1) > 0 &&
        size(values, 2) > 0 &&
        size(values, 3) > 0 &&
        size(values, 4) > 0 || throw(ArgumentError(
            "layer KV cache dimensions must be positive",
        ))
    size(keys, 1) == size(values, 1) &&
        size(keys, 2) == size(values, 2) &&
        size(keys, 3) == size(values, 3) &&
        size(keys, 4) == size(values, 4) || throw(DimensionMismatch(
            "layer KV cache key and value shapes must match",
        ))
    eltype(keys) == eltype(values) || throw(ArgumentError(
        "layer KV cache key and value dtypes must match",
    ))
    keys === values && throw(ArgumentError(
        "layer KV cache keys and values must use distinct storage",
    ))
    return nothing
end

function LayerKVCache(keys::AbstractArray, values::AbstractArray)
    _validate_layer_kv_arrays(keys, values)
    get_device(keys) == get_device(values) || throw(ArgumentError(
        "layer KV cache keys and values must use the same device",
    ))
    return LayerKVCache(_LAYER_KV_CACHE_VALIDATED, keys, values)
end

LayerKVCache() = LayerKVCache(nothing, nothing)

function Base.length(cache::LayerKVCache)
    cache.keys === nothing && return 0
    return size(cache.keys, 3)
end

Base.isempty(cache::LayerKVCache) = length(cache) == 0

"""
    GPTKVCache(layers, position, batch_size)

Per-request KV cache for a decoder-only GPT model.

`position` is the number of tokens already processed. KV data is deliberately
kept separate from Lux model state because it belongs to one generation
request, not to the model itself.
"""
struct _GPTKVCacheValidated end
const _GPT_KV_CACHE_VALIDATED = _GPTKVCacheValidated()

struct GPTKVCache{C}
    layers::C
    position::Int
    batch_size::Int

    function GPTKVCache(
        ::_GPTKVCacheValidated,
        layers::C,
        position::Int,
        batch_size::Int,
    ) where {C}
        return new{C}(layers, position, batch_size)
    end
end

function _validate_gpt_kv_cache_layers(
    layers,
    position::Int,
    batch_size::Int,
)
    layers isa Tuple || throw(ArgumentError(
        "GPT KV cache layers must be a tuple",
    ))
    isempty(layers) && throw(ArgumentError(
        "GPT KV cache layers must not be empty",
    ))

    expected_shape = nothing
    expected_dtype = nothing
    expected_device = nothing
    seen_storage = IdDict{Any,Nothing}()
    for (layer_index, layer) in enumerate(layers)
        layer isa LayerKVCache || throw(ArgumentError(
            "GPT KV cache layer $layer_index must be LayerKVCache storage",
        ))
        keys = layer.keys
        values = layer.values
        if position == 0
            keys === nothing && values === nothing || throw(DimensionMismatch(
                "empty GPT KV cache contains layer storage",
            ))
            continue
        end
        keys === nothing && throw(DimensionMismatch(
            "populated GPT KV cache is missing layer $layer_index storage",
        ))
        values === nothing && throw(DimensionMismatch(
            "populated GPT KV cache is missing layer $layer_index storage",
        ))
        keys isa AbstractArray && values isa AbstractArray || throw(ArgumentError(
            "GPT KV cache keys and values must be arrays",
        ))
        _validate_layer_kv_arrays(keys, values)
        get_device(keys) == get_device(values) || throw(ArgumentError(
            "GPT KV cache keys and values must use the same device",
        ))
        size(keys, 3) == position || throw(DimensionMismatch(
            "GPT KV cache token dimension must match position",
        ))
        size(keys, 4) == batch_size || throw(DimensionMismatch(
            "GPT KV cache batch dimension must match batch_size",
        ))

        shape = size(keys)
        dtype = eltype(keys)
        device = get_device(keys)
        if expected_shape === nothing
            expected_shape = shape
            expected_dtype = dtype
            expected_device = device
        else
            shape == expected_shape || throw(DimensionMismatch(
                "GPT KV cache layer shapes must match",
            ))
            dtype == expected_dtype || throw(ArgumentError(
                "GPT KV cache layer dtypes must match",
            ))
            device == expected_device || throw(ArgumentError(
                "GPT KV cache layer devices must match",
            ))
        end
        for storage in (keys, values)
            haskey(seen_storage, storage) && throw(ArgumentError(
                "GPT KV cache layers must use distinct storage",
            ))
            seen_storage[storage] = nothing
        end
    end
    return nothing
end

function GPTKVCache(layers, position, batch_size)
    resolved_position = _strict_host_int(position, "GPT KV cache position")
    resolved_batch = _strict_host_int(batch_size, "GPT KV cache batch_size")
    resolved_position >= 0 || throw(ArgumentError(
        "GPT KV cache position must be non-negative",
    ))
    resolved_batch > 0 || throw(ArgumentError(
        "GPT KV cache batch_size must be positive",
    ))
    _validate_gpt_kv_cache_layers(layers, resolved_position, resolved_batch)
    return GPTKVCache(
        _GPT_KV_CACHE_VALIDATED,
        layers,
        resolved_position,
        resolved_batch,
    )
end

Base.length(cache::GPTKVCache) = cache.position
Base.isempty(cache::GPTKVCache) = cache.position == 0

"""
    init_kv_cache(model; batch_size=1)

Create an empty cache for `model`. Storage is allocated lazily during `prefill`
so its dtype and device always match the model projections.
"""
function init_kv_cache(model::GPTModel; batch_size::Integer=1)
    resolved_batch = _strict_host_int(batch_size, "`batch_size`")
    resolved_batch > 0 || throw(ArgumentError("`batch_size` must be positive"))
    layers = ntuple(_ -> LayerKVCache(), model.num_layers)
    return GPTKVCache(layers, 0, resolved_batch)
end

function _validate_kv_cache(model::GPTModel, cache::GPTKVCache)
    length(cache.layers) == model.num_layers ||
        throw(DimensionMismatch("cache layer count does not match model.num_layers"))
    0 <= cache.position <= model.max_seq_len ||
        throw(ArgumentError("cache position is outside 0:model.max_seq_len"))
    cache.batch_size > 0 || throw(ArgumentError("cache batch size must be positive"))

    expected_shape = (
        model.head_dim,
        model.num_kv_heads,
        cache.position,
        cache.batch_size,
    )
    for (layer_index, layer_cache) in enumerate(cache.layers)
        length(layer_cache) == cache.position ||
            throw(DimensionMismatch("all layer caches must match cache.position"))

        if !isempty(layer_cache)
            size(layer_cache.keys) == expected_shape &&
                size(layer_cache.values) == expected_shape || throw(DimensionMismatch(
                    "layer $layer_index cache shape does not match model geometry",
                ))
        end
    end

    return nothing
end

function _append_kv(cache::LayerKVCache, keys, values)
    keys isa AbstractArray && values isa AbstractArray || throw(ArgumentError(
        "new layer KV cache keys and values must be arrays",
    ))
    _validate_layer_kv_arrays(keys, values)

    if isempty(cache)
        return LayerKVCache(_LAYER_KV_CACHE_VALIDATED, keys, values)
    end

    _validate_layer_kv_arrays(cache.keys, cache.values)
    size(cache.keys, 1) == size(keys, 1) ||
        throw(DimensionMismatch("cached and new key head dimensions do not match"))
    size(cache.keys, 2) == size(keys, 2) ||
        throw(DimensionMismatch("cached and new key head counts do not match"))
    size(cache.keys, 4) == size(keys, 4) ||
        throw(DimensionMismatch("cached and new key batch sizes do not match"))
    eltype(cache.keys) == eltype(keys) || throw(ArgumentError(
        "cached and new key/value dtypes do not match",
    ))

    return LayerKVCache(
        _LAYER_KV_CACHE_VALIDATED,
        cat(cache.keys, keys; dims=3),
        cat(cache.values, values; dims=3),
    )
end

function _attention_with_kv_cache(
    attn::MultiHeadAttention,
    x,
    ps,
    st::NamedTuple,
    cache::LayerKVCache;
    start_pos::Int,
)
    _, num_tokens, batch_size = size(x)
    cached_tokens = length(cache)

    cached_tokens == start_pos - 1 ||
        throw(ArgumentError("`start_pos` must immediately follow the cached sequence"))
    cached_tokens > 0 && num_tokens != 1 &&
        throw(ArgumentError("incremental decoding accepts exactly one new token"))

    queries, st_q_proj = attn.q_proj(x, ps.q_proj, st.q_proj)
    keys, st_k_proj = attn.k_proj(x, ps.k_proj, st.k_proj)
    values, st_v_proj = attn.v_proj(x, ps.v_proj, st.v_proj)

    queries = reshape(queries, attn.head_dim, attn.num_heads, num_tokens, batch_size)
    keys = reshape(keys, attn.head_dim, attn.num_kv_heads, num_tokens, batch_size)
    values = reshape(values, attn.head_dim, attn.num_kv_heads, num_tokens, batch_size)

    if attn.use_qk_norm
        queries = _apply_qk_norm(queries, ps.q_norm.scale, attn.qk_norm_epsilon)
        keys = _apply_qk_norm(keys, ps.k_norm.scale, attn.qk_norm_epsilon)
    end

    if attn.use_rope
        queries = apply_rope(
            queries,
            st.rope_cos_cache,
            st.rope_sin_cache;
            start_pos,
            rope_style=attn.rope_style,
        )
        keys = apply_rope(
            keys,
            st.rope_cos_cache,
            st.rope_sin_cache;
            start_pos,
            rope_style=attn.rope_style,
        )
    end

    # Under GQA the cache stores only num_kv_heads heads per layer.
    new_cache = _append_kv(cache, keys, values)

    # Prefill computes several queries at once and therefore needs the causal
    # mask. During decode, the cache contains only past/current positions, so a
    # one-token query can attend to every cached key without an additional mask.
    use_causal_mask = attn.is_causal && cached_tokens == 0
    context, _ = batched_scaled_dot_product_attention(
        queries,
        new_cache.keys,
        new_cache.values;
        is_causal=use_causal_mask,
    )

    context = reshape(context, attn.d_out, num_tokens, batch_size)
    y, st_o_proj = attn.o_proj(context, ps.o_proj, st.o_proj)

    return (
        y,
        (;
            q_proj=st_q_proj,
            k_proj=st_k_proj,
            v_proj=st_v_proj,
            o_proj=st_o_proj,
            rope_cos_cache=st.rope_cos_cache,
            rope_sin_cache=st.rope_sin_cache,
        ),
        new_cache,
    )
end

function _block_with_kv_cache(
    block::TransformerBlock,
    x,
    ps,
    st::NamedTuple,
    cache::LayerKVCache;
    start_pos::Int,
)
    x_norm1, st_norm1 = block.norm1(x, ps.norm1, st.norm1)
    attn_out, st_attn, new_cache = _attention_with_kv_cache(
        block.attn,
        x_norm1,
        ps.attn,
        st.attn,
        cache;
        start_pos,
    )
    x = x .+ attn_out

    x_norm2, st_norm2 = block.norm2(x, ps.norm2, st.norm2)
    mlp_out, st_mlp = block.mlp(x_norm2, ps.mlp, st.mlp)
    y = x .+ mlp_out

    return (
        y,
        (;
            norm1=st_norm1,
            attn=st_attn,
            norm2=st_norm2,
            mlp=st_mlp,
        ),
        new_cache,
    )
end

function _prefill_logits_to_keep(value, seq_len::Int)
    keep = _strict_host_int(value, "logits_to_keep")
    0 <= keep <= seq_len || throw(ArgumentError(
        "logits_to_keep must be between zero and the prefill length",
    ))
    return keep
end

function _gpt_with_kv_cache(
    model::GPTModel,
    tokens,
    ps,
    st::NamedTuple,
    cache::GPTKVCache;
    start_pos::Int,
    logits_to_keep::Int=0,
)
    _validate_kv_cache(model, cache)

    ndims(tokens) == 2 ||
        throw(DimensionMismatch("`tokens` must have shape (seq_len, batch)"))
    seq_len, batch_size = size(tokens)
    seq_len > 0 || throw(ArgumentError("`tokens` must contain at least one token"))
    batch_size == cache.batch_size ||
        throw(DimensionMismatch("token batch size does not match cache.batch_size"))
    start_pos == cache.position + 1 ||
        throw(ArgumentError("`start_pos` must equal cache.position + 1"))
    start_pos + seq_len - 1 <= model.max_seq_len ||
        throw(ArgumentError("cached sequence exceeds model.max_seq_len"))

    x, st_token_embedding = model.token_embedding(
        tokens,
        ps.token_embedding,
        st.token_embedding,
    )
    x = _add_position_embedding(model, x, ps, start_pos)

    blocks = Tuple(values(model.blocks.layers))
    block_parameters = Tuple(values(ps.blocks))
    block_states = Tuple(values(st.blocks))
    new_block_states = Vector{Any}(undef, model.num_layers)
    new_layer_caches = Vector{Any}(undef, model.num_layers)

    for index in 1:model.num_layers
        x, new_block_states[index], new_layer_caches[index] = _block_with_kv_cache(
            blocks[index],
            x,
            block_parameters[index],
            block_states[index],
            cache.layers[index];
            start_pos,
        )
    end

    st_blocks = NamedTuple{keys(st.blocks)}(Tuple(new_block_states))
    x = _prefill_projection_input(x, logits_to_keep)
    x, st_final_norm = model.final_norm(x, ps.final_norm, st.final_norm)
    logits, st_lm_head = _project_logits(model, x, ps, st.lm_head)

    new_state = (;
        token_embedding=st_token_embedding,
        blocks=st_blocks,
        final_norm=st_final_norm,
        lm_head=st_lm_head,
    )
    new_cache = GPTKVCache(
        _GPT_KV_CACHE_VALIDATED,
        Tuple(new_layer_caches),
        cache.position + seq_len,
        cache.batch_size,
    )

    return logits, new_cache, new_state
end

# Small positional wrappers used by the XLA benchmark harness. Dynamic cache
# shapes are intentionally preserved: each cached length produces a distinct
# executable, making recompilation costs visible instead of hiding them behind
# the fixed-shape cache path.
function _dynamic_gpt_prefill_kernel(model, tokens, ps, st, cache)
    return _gpt_with_kv_cache(
        model,
        tokens,
        ps,
        st,
        cache;
        start_pos=1,
    )
end

function _dynamic_gpt_decode_kernel(model, tokens, ps, st, cache)
    return _gpt_with_kv_cache(
        model,
        tokens,
        ps,
        st,
        cache;
        start_pos=cache.position + 1,
    )
end

"""
    prefill(model, ps, st, prompt_tokens, cache; device=get_device(ps), logits_to_keep=0)

Process a complete prompt and populate every layer's dynamic or static KV cache.
For a prompt of length `N`, return logits at all positions by default. Set
`logits_to_keep=k` with `1 <= k <= N` to normalize and project only the last
`k` positions, returning logits of shape `(vocab_size, k, batch_size)`.
The cache always advances by `N` positions.

Returns `(logits, updated_cache, updated_state)`. `cache` must be empty; later
single-token updates should use `decode_step`.
"""
function prefill(
    model::GPTModel,
    ps,
    st::NamedTuple,
    prompt_tokens,
    cache::GPTKVCache;
    device=get_device(ps),
    logits_to_keep=0,
)
    _validate_kv_cache(model, cache)
    isempty(cache) || throw(ArgumentError("`prefill` requires an empty cache"))

    tokens = _prefill_token_matrix(prompt_tokens)
    size(tokens, 2) == cache.batch_size ||
        throw(DimensionMismatch("prompt batch size does not match cache.batch_size"))
    _validate_generation_ids(tokens, model.vocab_size)
    keep = _prefill_logits_to_keep(logits_to_keep, size(tokens, 1))

    return _gpt_with_kv_cache(
        model,
        device(tokens),
        ps,
        st,
        cache;
        start_pos=1,
        logits_to_keep=keep,
    )
end

"""
    decode_step(model, ps, st, token, cache; device=get_device(ps))

Append one token per batch item and compute logits for that new position.

Returns `(logits, updated_cache, updated_state)`. The logits shape is
`(vocab_size, 1, batch)`.
"""
function decode_step(
    model::GPTModel,
    ps,
    st::NamedTuple,
    token,
    cache::GPTKVCache;
    device=get_device(ps),
)
    _validate_kv_cache(model, cache)
    isempty(cache) && throw(ArgumentError("call `prefill` before `decode_step`"))
    cache.position < model.max_seq_len ||
        throw(ArgumentError("KV cache has reached model.max_seq_len"))

    tokens = _decode_token_matrix(token, cache.batch_size)
    _validate_generation_ids(tokens, model.vocab_size)

    return _gpt_with_kv_cache(
        model,
        device(tokens),
        ps,
        st,
        cache;
        start_pos=cache.position + 1,
    )
end

"""
    generate_cached(model, ps, st, prompt_tokens; cache=:dynamic, kwargs...)

Autoregressively generate token ids using prompt prefill followed by one-token
KV-cached decoding. The return value matches `generate`:
`(generated_tokens, updated_state)`.

The processed context must fit in `model.max_seq_len`. By default the cache
grows with the sequence. Set `cache=:static` to preallocate exactly
`length(prompt_tokens) + max_new_tokens - 1` positions for a positive budget.
The last generated token never needs to enter the cache.

Host sampling supports the same `temperature`, `top_k`, `top_p`, `min_p` and
history controls (`repetition_penalty`, `presence_penalty`, `frequency_penalty`,
`repetition_window` and `penalize_prompt`) as [`generate`](@ref).
Set `stop_token_ids` for individual IDs,
`stop_token_sequences` for sequences of newly generated IDs, or return
`:stop` from `on_token(id)`. The entire match is included in the output
and sent to the callback, then generation ends without another decode.
Use `min_new_tokens=m` to suppress individual stop IDs on draws 1 through
`m` as in [`generate`](@ref). Other stops remain active throughout.
The full requested budget must fit even with early stopping.
Set `return_details=true` to also return the stop reason and actual token
counts in a third tuple element, following [`generate`](@ref).
"""
function generate_cached(
    model::GPTModel,
    ps,
    st::NamedTuple,
    prompt_tokens;
    cache::Symbol=:dynamic,
    max_new_tokens::Int=100,
    min_new_tokens=0,
    temperature::Real=1.0f0,
    top_k=nothing,
    top_p=nothing,
    min_p=nothing,
    repetition_penalty=1f0,
    presence_penalty=0f0,
    frequency_penalty=0f0,
    repetition_window=nothing,
    penalize_prompt=true,
    stop_token_ids=nothing,
    stop_token_sequences=nothing,
    on_token=nothing,
    return_details::Bool=false,
    rng::AbstractRNG=default_rng(),
    device=get_device(ps),
)
    max_new_tokens >= 0 ||
        throw(ArgumentError("`max_new_tokens` must be non-negative"))
    cache in (:dynamic, :static) || throw(ArgumentError("cache must be :dynamic or :static"))

    generated = Int.(collect(prompt_tokens))
    isempty(generated) && throw(ArgumentError("`prompt_tokens` must not be empty"))
    _validate_generation_ids(generated, model.vocab_size)

    stops = _generation_stops(stop_token_ids, model.vocab_size, on_token)
    suppress_until = _generation_minimum(min_new_tokens, max_new_tokens, stops, model.vocab_size)
    patterns = _generation_stop_sequences(stop_token_sequences, model.vocab_size)
    repetition = _hf_repetition_policy(repetition_penalty, repetition_window, penalize_prompt;
                                       presence_penalty, frequency_penalty)
    prompt_count = length(generated)
    reason = :length
    max_new_tokens == 0 && return _generation_result(generated, st, prompt_count, reason, return_details)

    # The final sampled token does not need to be fed back into the model.
    length(generated) <= model.max_seq_len - (max_new_tokens - 1) || throw(ArgumentError(
        "prompt plus generated context exceeds model.max_seq_len; " *
        "reduce `max_new_tokens` or use `generate` with sliding context",
    ))

    sampling = _sampling_request(temperature, top_k, top_p, min_p)
    history = _hf_repetition_history(repetition, generated)
    initial = if cache === :static
        init_static_kv_cache(model; capacity=length(generated) + (max_new_tokens - 1),
                             dtype=_parameter_cache_eltype(ps), device)
    else
        init_kv_cache(model; batch_size=1)
    end
    logits, kv, st_current = prefill(
        model,
        ps,
        st,
        generated,
        initial;
        device,
        logits_to_keep=1,
    )
    host = cpu_device()

    for step in 1:max_new_tokens
        last_logits = vec(host(@view(logits[:, end, 1])))
        suppressed = step <= suppress_until ? stops : ()
        next_id = _generation_token(last_logits, rng, sampling, suppressed, history, model.vocab_size)
        push!(generated, next_id)
        reason = _generation_stop_reason!(next_id, stops, patterns, on_token)
        reason === :length || break

        if step < max_new_tokens
            logits, kv, st_current = decode_step(
                model,
                ps,
                st_current,
                next_id,
                kv;
                device,
            )
        end
    end

    return _generation_result(generated, st_current, prompt_count, reason, return_details)
end
