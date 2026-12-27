using Lux
using MLDataDevices: cpu_device, get_device
using NNlib: batched_mul, softmax
using Random: AbstractRNG, default_rng
import Reactant

struct _StaticLayerKVCacheValidated end
const _STATIC_LAYER_KV_CACHE_VALIDATED = _StaticLayerKVCacheValidated()

"""
    StaticLayerKVCache(keys, values)

Preallocated key/value storage for one Transformer layer. Both tensors have
the following fixed shape.

    (head_dim, num_kv_heads, max_seq_len, batch)

Only the prefix selected by `StaticGPTKVCache.position` is logically valid.
"""
struct StaticLayerKVCache{K,V}
    keys::K
    values::V

    function StaticLayerKVCache(
        ::_StaticLayerKVCacheValidated,
        keys::K,
        values::V,
    ) where {K,V}
        return new{K,V}(keys, values)
    end
end

function StaticLayerKVCache(keys::AbstractArray, values::AbstractArray)
    _validate_layer_kv_arrays(keys, values)
    eltype(keys) <: AbstractFloat || throw(ArgumentError(
        "static layer KV cache storage must contain floating-point values",
    ))
    get_device(keys) == get_device(values) || throw(ArgumentError(
        "static layer KV cache keys and values must use the same device",
    ))
    return StaticLayerKVCache(
        _STATIC_LAYER_KV_CACHE_VALIDATED,
        keys,
        values,
    )
end

struct _StaticGPTKVCacheValidated end
const _STATIC_GPT_KV_CACHE_VALIDATED = _StaticGPTKVCacheValidated()

"""
    StaticGPTKVCache(layers, position, batch_size, max_seq_len)

Fixed-shape per-request KV cache. The arrays retain their size during decoding,
so one XLA executable can be reused for every token position.
The four-argument constructor expects the full model window. Use
`init_static_kv_cache(model; capacity=...)` to reserve a shorter window.

`position` stores the number of processed tokens. On ordinary CPU/GPU paths it
is an `Int32`. XLA uses a tracked `Reactant.ConcreteRNumber{Int32}` so the value
can change without changing the compiled program.
"""
struct StaticGPTKVCache{C,P}
    layers::C
    position::P
    batch_size::Int
    # Keep physical capacity separate from the model window. Manually
    # constructed caches retain the original full-window contract.
    max_seq_len::Int
    model_max_seq_len::Int

    function StaticGPTKVCache(
        ::_StaticGPTKVCacheValidated,
        layers::C,
        position::P,
        batch_size::Int,
        max_seq_len::Int,
        model_max_seq_len::Int=max_seq_len,
    ) where {C,P}
        return new{C,P}(layers, position, batch_size, max_seq_len, model_max_seq_len)
    end
end

function _validate_static_gpt_kv_cache_layers(
    layers,
    batch_size::Int,
    max_seq_len::Int,
)
    layers isa Tuple || throw(ArgumentError(
        "static GPT KV cache layers must be a tuple",
    ))
    isempty(layers) && throw(ArgumentError(
        "static GPT KV cache layers must not be empty",
    ))

    expected_shape = nothing
    expected_dtype = nothing
    expected_device = nothing
    seen_storage = IdDict{Any,Nothing}()
    for (layer_index, layer) in enumerate(layers)
        layer isa StaticLayerKVCache || throw(ArgumentError(
            "static GPT KV cache layer $layer_index must be StaticLayerKVCache storage",
        ))
        keys = layer.keys
        values = layer.values
        keys isa AbstractArray && values isa AbstractArray || throw(ArgumentError(
            "static GPT KV cache keys and values must be arrays",
        ))
        _validate_layer_kv_arrays(keys, values)
        eltype(keys) <: AbstractFloat || throw(ArgumentError(
            "static GPT KV cache storage must contain floating-point values",
        ))
        get_device(keys) == get_device(values) || throw(ArgumentError(
            "static GPT KV cache keys and values must use the same device",
        ))
        size(keys, 3) == max_seq_len || throw(DimensionMismatch(
            "static GPT KV cache token capacity must match max_seq_len",
        ))
        size(keys, 4) == batch_size || throw(DimensionMismatch(
            "static GPT KV cache batch dimension must match batch_size",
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
                "static GPT KV cache layer shapes must match",
            ))
            dtype == expected_dtype || throw(ArgumentError(
                "static GPT KV cache layer dtypes must match",
            ))
            device == expected_device || throw(ArgumentError(
                "static GPT KV cache layer devices must match",
            ))
        end
        for storage in (keys, values)
            haskey(seen_storage, storage) && throw(ArgumentError(
                "static GPT KV cache layers must use distinct storage",
            ))
            seen_storage[storage] = nothing
        end
    end
    return nothing
end

function _static_gpt_kv_cache_max_seq_len(max_seq_len)
    resolved = _strict_host_int(
        max_seq_len,
        "static GPT KV cache max_seq_len",
    )
    resolved > 0 || throw(ArgumentError(
        "static GPT KV cache max_seq_len must be positive",
    ))
    resolved <= typemax(Int32) || throw(ArgumentError(
        "static GPT KV cache max_seq_len exceeds Int32 position capacity",
    ))
    return resolved
end

function _static_gpt_kv_cache_position(position, max_seq_len::Int)
    if position isa Reactant.ConcreteRNumber{Int32}
        host_position = Int(position)
        0 <= host_position <= max_seq_len || throw(ArgumentError(
            "static GPT KV cache position must be in 0:max_seq_len",
        ))
        return position
    end
    position isa Reactant.ConcreteRNumber && throw(ArgumentError(
        "static GPT KV cache tracked position must contain Int32 values",
    ))
    host_position = _strict_host_int(position, "static GPT KV cache position")
    0 <= host_position <= max_seq_len || throw(ArgumentError(
        "static GPT KV cache position must be in 0:max_seq_len",
    ))
    return Int32(host_position)
end

function StaticGPTKVCache(layers, position, batch_size, max_seq_len)
    resolved_batch = _strict_host_int(
        batch_size,
        "static GPT KV cache batch_size",
    )
    resolved_max_seq_len = _static_gpt_kv_cache_max_seq_len(max_seq_len)
    resolved_batch > 0 || throw(ArgumentError(
        "static GPT KV cache batch_size must be positive",
    ))
    resolved_position = _static_gpt_kv_cache_position(
        position,
        resolved_max_seq_len,
    )
    _validate_static_gpt_kv_cache_layers(
        layers,
        resolved_batch,
        resolved_max_seq_len,
    )
    return StaticGPTKVCache(
        _STATIC_GPT_KV_CACHE_VALIDATED,
        layers,
        resolved_position,
        resolved_batch,
        resolved_max_seq_len,
    )
end

function Base.length(cache::StaticGPTKVCache)
    return Int(cache.position)
end

Base.isempty(cache::StaticGPTKVCache) = length(cache) == 0

function _model_blocks(model::GPTModel)
    return Tuple(values(model.blocks.layers))
end

function _parameter_cache_eltype(ps)
    first_block = first(Tuple(values(ps.blocks)))
    return eltype(first_block.attn.k_proj.weight)
end

function _static_cache_capacity(model::GPTModel, capacity)
    resolved = _strict_host_int(capacity, "`capacity`")
    1 <= resolved <= model.max_seq_len || throw(ArgumentError(
        "`capacity` must be in 1:model.max_seq_len"))
    return _static_gpt_kv_cache_max_seq_len(resolved)
end

"""
    init_static_kv_cache(model; batch_size=1, capacity=model.max_seq_len, dtype=Float32,
                         device=Lux.cpu_device())

Allocate fixed-capacity K/V buffers for every Transformer layer. This cache can
be used eagerly through the normal `prefill` and `decode_step` functions, or as
the backing storage for `XLAKVDecoder`. Set `capacity` to a positive integer
up to the model's window to allocate only that many slots per layer. The
returned cache's `max_seq_len` is this physical limit.
"""
function init_static_kv_cache(
    model::GPTModel;
    batch_size::Integer=1,
    capacity=model.max_seq_len,
    dtype::Type{<:AbstractFloat}=Float32,
    device=Lux.cpu_device(),
)
    resolved_batch = _strict_host_int(batch_size, "`batch_size`")
    resolved_batch > 0 || throw(ArgumentError("`batch_size` must be positive"))
    slots = _static_cache_capacity(model, capacity)

    layers = map(_model_blocks(model)) do block
        shape = (
            block.attn.head_dim,
            block.attn.num_kv_heads,
            slots,
            resolved_batch,
        )
        return StaticLayerKVCache(
            device(zeros(dtype, shape)),
            device(zeros(dtype, shape)),
        )
    end

    return StaticGPTKVCache(
        _STATIC_GPT_KV_CACHE_VALIDATED,
        layers,
        Int32(0),
        resolved_batch,
        slots,
        model.max_seq_len,
    )
end

function _validate_static_kv_cache(
    model::GPTModel,
    cache::StaticGPTKVCache;
    host_position=nothing,
)
    _validate_static_gpt_kv_cache_layers(
        cache.layers,
        cache.batch_size,
        cache.max_seq_len,
    )
    length(cache.layers) == model.num_layers ||
        throw(DimensionMismatch("cache layer count does not match model.num_layers"))
    1 <= cache.max_seq_len <= cache.model_max_seq_len == model.max_seq_len ||
        throw(DimensionMismatch("cache capacity does not match model.max_seq_len"))
    cache.batch_size > 0 || throw(ArgumentError("cache batch size must be positive"))

    cache.position isa Int32 ||
        cache.position isa Reactant.ConcreteRNumber{Int32} || throw(ArgumentError(
            "static GPT KV cache position must be Int32 or a tracked Int32 scalar",
        ))
    # XLA callers maintain this mirror explicitly, so structural/model preflight
    # does not materialize the tracked device scalar once per decoded token.
    position = if host_position === nothing
        Int(cache.position)
    else
        resolved = _strict_host_int(
            host_position,
            "static GPT KV cache host_position",
        )
        if cache.position isa Int32
            Int(cache.position) == resolved || throw(ArgumentError(
                "static GPT KV cache host position does not match position",
            ))
        elseif !(cache.position isa Reactant.ConcreteRNumber{Int32})
            throw(ArgumentError(
                "static GPT KV cache position must be Int32 or a tracked Int32 scalar",
            ))
        end
        resolved
    end
    0 <= position <= cache.max_seq_len ||
        throw(ArgumentError("cache position is outside 0:max_seq_len"))

    for (layer_index, (block, layer_cache)) in enumerate(zip(
        _model_blocks(model),
        cache.layers,
    ))
        expected_shape = (
            block.attn.head_dim,
            block.attn.num_kv_heads,
            cache.max_seq_len,
            cache.batch_size,
        )
        size(layer_cache.keys) == expected_shape ||
            throw(DimensionMismatch(
                "static layer $layer_index key cache has an invalid model shape",
            ))
        size(layer_cache.values) == expected_shape ||
            throw(DimensionMismatch(
                "static layer $layer_index value cache has an invalid model shape",
            ))
    end

    return position
end

function _apply_rope_single_position(
    x,
    cos_cache,
    sin_cache,
    position,
    rope_style::Symbol,
)
    D, H, _, B = size(x)
    half_dim = D ÷ 2

    x1, x2 = if rope_style === :interleaved
        x_pairs = reshape(x, 2, half_dim, H, 1, B)
        selectdim(x_pairs, 1, 1), selectdim(x_pairs, 1, 2)
    else
        x_halves = reshape(x, half_dim, 2, H, 1, B)
        selectdim(x_halves, 2, 1), selectdim(x_halves, 2, 2)
    end

    cos_values = reshape(eltype(x).(cos_cache[:, position]), half_dim, 1, 1, 1)
    sin_values = reshape(eltype(x).(sin_cache[:, position]), half_dim, 1, 1, 1)

    y1 = x1 .* cos_values .- x2 .* sin_values
    y2 = x1 .* sin_values .+ x2 .* cos_values
    if rope_style === :interleaved
        y_pairs = cat(
            reshape(y1, 1, half_dim, H, 1, B),
            reshape(y2, 1, half_dim, H, 1, B);
            dims=1,
        )
        return reshape(y_pairs, D, H, 1, B)
    end

    return cat(y1, y2; dims=1)
end

# Eager decoding knows the logical length on the host. Slice before casting
# or rearranging K/V, so unused capacity costs no work and is never read.
function _static_attention_prefix(k, v, valid_length::Integer)
    n = _strict_host_int(valid_length, "valid_length")
    1 <= n <= size(k, 3) || throw(ArgumentError("valid_length is outside the cache"))
    # Permuting cropped views directly is slow on CPU. Materialize only the
    # prefix, or reuse Float32 storage when the entire cache is valid.
    if n == size(k, 3) && eltype(k) === Float32 && eltype(v) === Float32
        return k, v, nothing
    end
    keys = Float32.(view(k, :, :, 1:n, :))
    values = Float32.(view(v, :, :, 1:n, :))
    return keys, values, nothing
end

# A tracked XLA position must not change the compiled shapes. Clear inactive
# entries before both products: zero attention times NaN or Inf is still NaN.
function _static_attention_prefix(k, v, valid_length)
    capacity = size(k, 3)
    positions = similar(k, Int32, 1, capacity, 1)
    copyto!(positions, reshape(Int32.(collect(1:capacity)), 1, capacity, 1))
    visible = positions .<= valid_length
    active = reshape(visible, 1, 1, capacity, 1)
    # Keep the casts separate so Reactant traces array conversions without
    # trying to construct a host Float32 from a traced scalar.
    k32 = Float32.(k)
    v32 = Float32.(v)
    keys = ifelse.(active, k32, 0.0f0)
    values = ifelse.(active, v32, 0.0f0)
    return keys, values, visible
end

function _scaled_dot_product_attention_valid_prefix(
    q,
    k,
    v,
    valid_length,
)
    k, v, visible = _static_attention_prefix(k, v, valid_length)
    D, H, Tq, B = size(q)
    _, Hk, Tk, _ = size(k)
    @assert H % Hk == 0
    groups = H ÷ Hk
    HkB = Hk * B

    # Fold query-head groups into the row dimension (see
    # `_grouped_scaled_dot_product_attention`); groups == 1 reduces to the
    # original full-head layout.
    q3 = if groups == 1
        reshape(permutedims(Float32.(q), (3, 1, 2, 4)), Tq, D, HkB)
    else
        qp = permutedims(Float32.(q), (3, 1, 2, 4))
        q5 = reshape(qp, Tq, D, groups, Hk, B)
        reshape(permutedims(q5, (1, 3, 2, 4, 5)), Tq * groups, D, HkB)
    end
    k3 = reshape(permutedims(k, (1, 3, 2, 4)), D, Tk, HkB)
    v3 = reshape(permutedims(v, (3, 1, 2, 4)), Tk, D, HkB)

    scores = batched_mul(q3, k3) .* inv(sqrt(Float32(D)))

    if visible !== nothing
        scores = ifelse.(visible, scores, -Inf32)
    end

    weights = softmax(scores; dims=2)
    context3 = batched_mul(weights, v3)
    context = if groups == 1
        permutedims(reshape(context3, Tq, D, H, B), (2, 3, 1, 4))
    else
        context5 = permutedims(
            reshape(context3, Tq, groups, D, Hk, B),
            (3, 2, 4, 1, 5),
        )
        reshape(context5, D, H, Tq, B)
    end

    return eltype(q).(context)
end

function _static_attention_prefill!(
    attn::MultiHeadAttention,
    x,
    ps,
    st::NamedTuple,
    cache::StaticLayerKVCache,
)
    _, num_tokens, batch_size = size(x)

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
            start_pos=1,
            rope_style=attn.rope_style,
        )
        keys = apply_rope(
            keys,
            st.rope_cos_cache,
            st.rope_sin_cache;
            start_pos=1,
            rope_style=attn.rope_style,
        )
    end

    cache.keys[:, :, 1:num_tokens, :] .= keys
    cache.values[:, :, 1:num_tokens, :] .= values

    context, _ = batched_scaled_dot_product_attention(
        queries,
        keys,
        values;
        is_causal=attn.is_causal,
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
        cache,
    )
end

function _static_attention_decode!(
    attn::MultiHeadAttention,
    x,
    ps,
    st::NamedTuple,
    cache::StaticLayerKVCache,
    cached_tokens,
)
    _, _, batch_size = size(x)
    write_position = cached_tokens + one(cached_tokens)

    queries, st_q_proj = attn.q_proj(x, ps.q_proj, st.q_proj)
    keys, st_k_proj = attn.k_proj(x, ps.k_proj, st.k_proj)
    values, st_v_proj = attn.v_proj(x, ps.v_proj, st.v_proj)

    queries = reshape(queries, attn.head_dim, attn.num_heads, 1, batch_size)
    keys = reshape(keys, attn.head_dim, attn.num_kv_heads, 1, batch_size)
    values = reshape(values, attn.head_dim, attn.num_kv_heads, 1, batch_size)

    if attn.use_qk_norm
        queries = _apply_qk_norm(queries, ps.q_norm.scale, attn.qk_norm_epsilon)
        keys = _apply_qk_norm(keys, ps.k_norm.scale, attn.qk_norm_epsilon)
    end

    if attn.use_rope
        queries = _apply_rope_single_position(
            queries,
            st.rope_cos_cache,
            st.rope_sin_cache,
            write_position,
            attn.rope_style,
        )
        keys = _apply_rope_single_position(
            keys,
            st.rope_cos_cache,
            st.rope_sin_cache,
            write_position,
            attn.rope_style,
        )
    end

    cache.keys[:, :, write_position, :] = dropdims(keys; dims=3)
    cache.values[:, :, write_position, :] = dropdims(values; dims=3)

    context = _scaled_dot_product_attention_valid_prefix(
        queries,
        cache.keys,
        cache.values,
        write_position,
    )
    context = reshape(context, attn.d_out, 1, batch_size)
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
        cache,
    )
end

function _static_block_prefill!(
    block::TransformerBlock,
    x,
    ps,
    st::NamedTuple,
    cache::StaticLayerKVCache,
)
    x_norm1, st_norm1 = block.norm1(x, ps.norm1, st.norm1)
    attn_out, st_attn, cache = _static_attention_prefill!(
        block.attn,
        x_norm1,
        ps.attn,
        st.attn,
        cache,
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
        cache,
    )
end

function _static_block_decode!(
    block::TransformerBlock,
    x,
    ps,
    st::NamedTuple,
    cache::StaticLayerKVCache,
    cached_tokens,
)
    x_norm1, st_norm1 = block.norm1(x, ps.norm1, st.norm1)
    attn_out, st_attn, cache = _static_attention_decode!(
        block.attn,
        x_norm1,
        ps.attn,
        st.attn,
        cache,
        cached_tokens,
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
        cache,
    )
end

function _static_blocks_prefill!(
    ::Tuple{},
    x,
    ::Tuple{},
    ::Tuple{},
    ::Tuple{},
)
    return x, (), ()
end

function _static_blocks_prefill!(blocks::Tuple, x, ps::Tuple, st::Tuple, caches::Tuple)
    y, st_head, cache_head = _static_block_prefill!(
        first(blocks),
        x,
        first(ps),
        first(st),
        first(caches),
    )
    y, st_tail, cache_tail = _static_blocks_prefill!(
        Base.tail(blocks),
        y,
        Base.tail(ps),
        Base.tail(st),
        Base.tail(caches),
    )
    return y, (st_head, st_tail...), (cache_head, cache_tail...)
end

function _static_blocks_decode!(
    ::Tuple{},
    x,
    ::Tuple{},
    ::Tuple{},
    ::Tuple{},
    cached_tokens,
)
    return x, (), ()
end

function _static_blocks_decode!(
    blocks::Tuple,
    x,
    ps::Tuple,
    st::Tuple,
    caches::Tuple,
    cached_tokens,
)
    y, st_head, cache_head = _static_block_decode!(
        first(blocks),
        x,
        first(ps),
        first(st),
        first(caches),
        cached_tokens,
    )
    y, st_tail, cache_tail = _static_blocks_decode!(
        Base.tail(blocks),
        y,
        Base.tail(ps),
        Base.tail(st),
        Base.tail(caches),
        cached_tokens,
    )
    return y, (st_head, st_tail...), (cache_head, cache_tail...)
end

function _static_gpt_prefill_kernel!(
    model::GPTModel,
    tokens,
    ps,
    st::NamedTuple,
    cache::StaticGPTKVCache,
    logits_to_keep::Int=0,
)
    seq_len, _ = size(tokens)
    x, st_token_embedding = model.token_embedding(
        tokens,
        ps.token_embedding,
        st.token_embedding,
    )
    x = _add_position_embedding(model, x, ps, 1)

    x, st_blocks_tuple, layer_caches = _static_blocks_prefill!(
        _model_blocks(model),
        x,
        Tuple(values(ps.blocks)),
        Tuple(values(st.blocks)),
        cache.layers,
    )
    st_blocks = NamedTuple{keys(st.blocks)}(st_blocks_tuple)

    x = _prefill_projection_input(x, logits_to_keep)
    x, st_final_norm = model.final_norm(x, ps.final_norm, st.final_norm)
    logits, st_lm_head = _project_logits(model, x, ps, st.lm_head)

    new_state = (;
        token_embedding=st_token_embedding,
        blocks=st_blocks,
        final_norm=st_final_norm,
        lm_head=st_lm_head,
    )
    new_cache = StaticGPTKVCache(
        _STATIC_GPT_KV_CACHE_VALIDATED,
        layer_caches,
        cache.position + Int32(seq_len),
        cache.batch_size,
        cache.max_seq_len,
        cache.model_max_seq_len,
    )

    return logits, new_cache, new_state
end

function _static_gpt_decode_kernel!(
    model::GPTModel,
    tokens,
    ps,
    st::NamedTuple,
    cache::StaticGPTKVCache,
)
    x, st_token_embedding = model.token_embedding(
        tokens,
        ps.token_embedding,
        st.token_embedding,
    )
    x = _add_single_position_embedding(
        model,
        x,
        ps,
        cache.position + one(cache.position),
    )

    x, st_blocks_tuple, layer_caches = _static_blocks_decode!(
        _model_blocks(model),
        x,
        Tuple(values(ps.blocks)),
        Tuple(values(st.blocks)),
        cache.layers,
        cache.position,
    )
    st_blocks = NamedTuple{keys(st.blocks)}(st_blocks_tuple)

    x, st_final_norm = model.final_norm(x, ps.final_norm, st.final_norm)
    logits, st_lm_head = _project_logits(model, x, ps, st.lm_head)

    new_state = (;
        token_embedding=st_token_embedding,
        blocks=st_blocks,
        final_norm=st_final_norm,
        lm_head=st_lm_head,
    )
    new_cache = StaticGPTKVCache(
        _STATIC_GPT_KV_CACHE_VALIDATED,
        layer_caches,
        cache.position + one(cache.position),
        cache.batch_size,
        cache.max_seq_len,
        cache.model_max_seq_len,
    )

    return logits, new_cache, new_state
end

function prefill(
    model::GPTModel,
    ps,
    st::NamedTuple,
    prompt_tokens,
    cache::StaticGPTKVCache;
    device=get_device(ps),
    logits_to_keep=0,
)
    position = _validate_static_kv_cache(model, cache)
    position == 0 || throw(ArgumentError("`prefill` requires an empty cache"))

    tokens = _prefill_token_matrix(prompt_tokens)
    size(tokens, 2) == cache.batch_size ||
        throw(DimensionMismatch("prompt batch size does not match cache.batch_size"))
    size(tokens, 1) <= cache.max_seq_len ||
        throw(ArgumentError("prompt exceeds cache.max_seq_len"))
    _validate_generation_ids(tokens, model.vocab_size)
    keep = _prefill_logits_to_keep(logits_to_keep, size(tokens, 1))

    return _static_gpt_prefill_kernel!(
        model,
        device(tokens),
        ps,
        st,
        cache,
        keep,
    )
end

function decode_step(
    model::GPTModel,
    ps,
    st::NamedTuple,
    token,
    cache::StaticGPTKVCache;
    device=get_device(ps),
)
    position = _validate_static_kv_cache(model, cache)
    position == 0 && throw(ArgumentError("call `prefill` before `decode_step`"))
    position < cache.max_seq_len ||
        throw(ArgumentError("KV cache has reached cache.max_seq_len"))

    tokens = _decode_token_matrix(token, cache.batch_size)
    _validate_generation_ids(tokens, model.vocab_size)

    return _static_gpt_decode_kernel!(
        model,
        device(tokens),
        ps,
        st,
        cache,
    )
end

"""
    XLAKVDecoder(model, ps, st; batch_size=1, capacity=model.max_seq_len, xla_backend="gpu",
                 cache_eltype=nothing)

Stateful Reactant/XLA decoder with:

- one prefill executable cached per prompt shape;
- one fixed-shape decode executable reused at every token position;
- preallocated K/V buffers with no per-token `cat` or shape change.

The first call for a new prompt shape compiles prefill. The first decode call
compiles the single-token step. Later calls reuse those executables. The
optional `capacity` fixes the number of KV slots for the decoder's lifetime.
"""
mutable struct XLAKVDecoder{M,P,S,C,D}
    model::M
    parameters::P
    state::S
    cache::C
    device::D
    xla_backend::String
    cache_eltype::DataType
    const capacity::Int
    prefill_thunks::Dict{Tuple{Int,Int},Any}
    decode_thunk::Any
    host_position::Int
end

function _tracked_zero_position()
    return Reactant.to_rarray(Int32(0); track_numbers=true)
end

function _xla_static_cache(
    model::GPTModel,
    batch_size::Int,
    dtype::Type{<:AbstractFloat},
    device,
    capacity::Int=model.max_seq_len,
)
    cache = init_static_kv_cache(
        model;
        batch_size,
        capacity,
        dtype,
        device,
    )
    return StaticGPTKVCache(
        _STATIC_GPT_KV_CACHE_VALIDATED,
        cache.layers,
        _tracked_zero_position(),
        cache.batch_size,
        cache.max_seq_len,
        cache.model_max_seq_len,
    )
end

function XLAKVDecoder(
    model::GPTModel,
    ps,
    st::NamedTuple;
    batch_size::Int=1,
    capacity=model.max_seq_len,
    xla_backend::AbstractString="gpu",
    cache_eltype=nothing,
)
    xla_backend in ("cpu", "gpu", "tpu") ||
        throw(ArgumentError("`xla_backend` must be \"cpu\", \"gpu\", or \"tpu\""))
    batch_size > 0 || throw(ArgumentError("`batch_size` must be positive"))
    slots = _static_cache_capacity(model, capacity)

    Reactant.set_default_backend(String(xla_backend))
    device = Lux.reactant_device(; force=true)
    ps_xla, st_xla = device((ps, Lux.testmode(st)))

    dtype = cache_eltype === nothing ? _parameter_cache_eltype(ps_xla) : cache_eltype
    (dtype isa DataType && dtype <: AbstractFloat) ||
        throw(ArgumentError("`cache_eltype` must be an AbstractFloat type"))

    cache = _xla_static_cache(model, batch_size, dtype, device, slots)
    _validate_static_kv_cache(model, cache; host_position=0)

    return XLAKVDecoder(
        model,
        ps_xla,
        st_xla,
        cache,
        device,
        String(xla_backend),
        dtype,
        slots,
        Dict{Tuple{Int,Int},Any}(),
        nothing,
        0,
    )
end

function _validate_xla_cache(decoder::XLAKVDecoder)
    # Thunks specialize on the original storage shape. A different valid
    # capacity for the same model cannot reuse this decoder's executables.
    decoder.cache.max_seq_len == decoder.capacity || throw(DimensionMismatch(
        "cache capacity does not match the XLA decoder"))
    return _validate_static_kv_cache(
        decoder.model, decoder.cache; host_position=decoder.host_position)
end

function _reset_xla_cache!(decoder::XLAKVDecoder)
    Reactant.set_default_backend(decoder.xla_backend)
    decoder.cache = StaticGPTKVCache(
        _STATIC_GPT_KV_CACHE_VALIDATED,
        decoder.cache.layers,
        _tracked_zero_position(),
        decoder.cache.batch_size,
        decoder.cache.max_seq_len,
        decoder.cache.model_max_seq_len,
    )
    decoder.host_position = 0
    return decoder
end

"""
    xla_prefill!(decoder, prompt_tokens)

Compile or reuse a prompt-shape-specific XLA prefill executable, reset the
logical cache, and process the complete prompt.
"""
function xla_prefill!(decoder::XLAKVDecoder, prompt_tokens)
    _validate_xla_cache(decoder)
    tokens = _prefill_token_matrix(prompt_tokens)
    size(tokens, 2) == decoder.cache.batch_size ||
        throw(DimensionMismatch("prompt batch size does not match decoder batch size"))
    size(tokens, 1) > 0 || throw(ArgumentError("prompt must contain at least one token"))
    size(tokens, 1) <= decoder.cache.max_seq_len ||
        throw(ArgumentError("prompt exceeds decoder max_seq_len"))
    _validate_generation_ids(tokens, decoder.model.vocab_size)

    _reset_xla_cache!(decoder)
    tokens_xla = decoder.device(tokens)
    shape_key = size(tokens)

    if !haskey(decoder.prefill_thunks, shape_key)
        compiled_prefill = Reactant.@compile _static_gpt_prefill_kernel!(
            decoder.model,
            tokens_xla,
            decoder.parameters,
            decoder.state,
            decoder.cache,
        )
        decoder.prefill_thunks[shape_key] = compiled_prefill
    end

    logits, cache, state = decoder.prefill_thunks[shape_key](
        decoder.model,
        tokens_xla,
        decoder.parameters,
        decoder.state,
        decoder.cache,
    )
    decoder.cache = cache
    decoder.state = state
    decoder.host_position = size(tokens, 1)

    return logits, decoder.cache, decoder.state
end

"""
    xla_decode_step!(decoder, token)

Append one token per batch item. The first invocation compiles the fixed-shape
decode step; every later position reuses the same executable.
"""
function xla_decode_step!(decoder::XLAKVDecoder, token)
    _validate_xla_cache(decoder)
    decoder.host_position > 0 ||
        throw(ArgumentError("call `xla_prefill!` before `xla_decode_step!`"))
    decoder.host_position < decoder.cache.max_seq_len ||
        throw(ArgumentError("KV cache has reached cache.max_seq_len"))

    tokens = _decode_token_matrix(token, decoder.cache.batch_size)
    _validate_generation_ids(tokens, decoder.model.vocab_size)
    tokens_xla = decoder.device(tokens)

    if decoder.decode_thunk === nothing
        compiled_decode = Reactant.@compile _static_gpt_decode_kernel!(
            decoder.model,
            tokens_xla,
            decoder.parameters,
            decoder.state,
            decoder.cache,
        )
        decoder.decode_thunk = compiled_decode
    end

    logits, cache, state = decoder.decode_thunk(
        decoder.model,
        tokens_xla,
        decoder.parameters,
        decoder.state,
        decoder.cache,
    )
    decoder.cache = cache
    decoder.state = state
    decoder.host_position += 1

    return logits, decoder.cache, decoder.state
end

"""
    generate_xla_cached!(decoder, prompt_tokens; kwargs...)

Autoregressively generate one sequence with compiled XLA prefill and decode
steps. The decoder retains compiled thunks, so it can be reused for later
prompts without recompiling matching shapes.

Host sampling supports the same `temperature`, `top_k`, `top_p` and `min_p`
options as [`generate`](@ref). Sampling buffers are local to this call.
"""
function generate_xla_cached!(
    decoder::XLAKVDecoder,
    prompt_tokens;
    max_new_tokens::Int=100,
    temperature::Real=1.0f0,
    top_k=nothing,
    top_p=nothing,
    min_p=nothing,
    rng::AbstractRNG=default_rng(),
)
    decoder.cache.batch_size == 1 ||
        throw(ArgumentError("`generate_xla_cached!` currently requires batch_size=1"))
    max_new_tokens >= 0 ||
        throw(ArgumentError("`max_new_tokens` must be non-negative"))

    generated = Int.(collect(prompt_tokens))
    isempty(generated) && throw(ArgumentError("`prompt_tokens` must not be empty"))
    _validate_generation_ids(generated, decoder.model.vocab_size)

    max_new_tokens == 0 && return generated, decoder.state

    length(generated) <= decoder.cache.max_seq_len - (max_new_tokens - 1) || throw(ArgumentError(
        "prompt plus generated context exceeds cache.max_seq_len",
    ))

    sampling = _sampling_request(temperature, top_k, top_p, min_p)
    logits, _, _ = xla_prefill!(decoder, generated)
    host = cpu_device()

    for step in 1:max_new_tokens
        last_logits = vec(host(@view(logits[:, end, 1])))
        next_id = _sample_token(last_logits, rng, sampling)
        push!(generated, next_id)

        if step < max_new_tokens
            logits, _, _ = xla_decode_step!(decoder, next_id)
        end
    end

    return generated, decoder.state
end

"""
    generate_xla_cached!(decoder, tokenizer, prompt; kwargs...)

String convenience overload for compiled KV-cached generation.
"""
function generate_xla_cached!(
    decoder::XLAKVDecoder,
    tokenizer::Tokenizer,
    prompt::AbstractString;
    kwargs...
)
    generated_tokens, state = generate_xla_cached!(
        decoder,
        encode(tokenizer, prompt);
        kwargs...
    )
    return decode(tokenizer, generated_tokens), state
end
