using Lux
using ConcreteStructs
using NNlib: dot_product_attention
using MLDataDevices: get_device
using ChainRulesCore: ignore_derivatives

"""
    CrossAttention(query_dim, context_dim, num_heads; use_bias=true)

Multi-head cross-attention with independent query, key, value and output
projections. Call `layer((query, context, mask), ps, st)` with floating-point
arrays of shape `(query_dim, queries, batch)` and `(context_dim, keys, batch)`.
The output has the same shape as `query`.

The optional Boolean matrix `mask[key, batch]` marks valid context positions
with `true`. Each example must have at least one valid key. Omitting the mask
or passing `nothing` exposes all keys to every query. Only `query_dim` needs to
be divisible by `num_heads`.
"""
@concrete struct CrossAttention <: AbstractLuxContainerLayer{(
    :q_proj, :k_proj, :v_proj, :o_proj,
)}
    q_proj
    k_proj
    v_proj
    o_proj
    query_dim::Int
    context_dim::Int
    num_heads::Int
end

function CrossAttention(query_dim, context_dim, num_heads; use_bias=true)
    d = _attention_positive_host_int(query_dim, "query_dim")
    c = _attention_positive_host_int(context_dim, "context_dim")
    h = _attention_positive_host_int(num_heads, "num_heads")
    d % h == 0 || throw(ArgumentError("query_dim must be divisible by num_heads"))
    use_bias isa Bool || throw(ArgumentError("use_bias must be a Bool"))
    count = 2 * big(d) * (big(d) + c + 2 * use_bias)
    _attention_dimension_int(count, "CrossAttention parameter count")
    return CrossAttention(
        Dense(d, d; use_bias), Dense(c, d; use_bias),
        Dense(c, d; use_bias), Dense(d, d; use_bias), d, c, h,
    )
end

function _cross_attention_mask(mask, context)
    isnothing(mask) && return nothing
    return ignore_derivatives() do
        mask isa AbstractMatrix{Bool} ||
            throw(ArgumentError("expected a Boolean (keys, batch) mask"))
        size(mask) == (size(context, 2), size(context, 3)) ||
            throw(DimensionMismatch("mask must match the context length and batch size"))
        all(any(mask; dims=1)) || throw(ArgumentError("each example needs a visible context key"))
        get_device(context)(mask)
    end
end

_cross_attention_cast(T, x) = eltype(x) === T ? x : T.(x)

function (layer::CrossAttention)(input, ps, st::NamedTuple)
    input isa Tuple && length(input) in (2, 3) ||
        throw(ArgumentError("expected (query, context) or (query, context, mask)"))
    query, context = input
    for (x, width) in ((query, layer.query_dim), (context, layer.context_dim))
        x isa AbstractArray{<:AbstractFloat} && isconcretetype(eltype(x)) ||
            throw(ArgumentError("expected floating-point query and context arrays"))
        ndims(x) == 3 && size(x, 1) == width ||
            throw(DimensionMismatch("expected ($width, tokens, batch)"))
        isempty(x) && throw(ArgumentError("attention inputs must be nonempty"))
    end
    size(query, 3) == size(context, 3) || throw(DimensionMismatch("batch sizes differ"))
    visible = _cross_attention_mask(length(input) == 3 ? input[3] : nothing, context)
    keys, batch = size(context, 2), size(context, 3)
    # Hide padding before projection as well as in softmax. This keeps even
    # non-finite padding out of both V * weights and the parameter gradients.
    if !isnothing(visible)
        context = ifelse.(reshape(visible, 1, keys, batch), context, zero(eltype(context)))
    end
    q, q_proj = layer.q_proj(query, ps.q_proj, st.q_proj)
    k, k_proj = layer.k_proj(context, ps.k_proj, st.k_proj)
    v, v_proj = layer.v_proj(context, ps.v_proj, st.v_proj)
    mask = isnothing(visible) ? nothing : reshape(visible, keys, 1, 1, batch)
    T = promote_type(Float32, eltype(q), eltype(k), eltype(v))
    result, _ = dot_product_attention(
        _cross_attention_cast(T, q), _cross_attention_cast(T, k), _cross_attention_cast(T, v);
        nheads=layer.num_heads, mask,
    )
    y, o_proj = layer.o_proj(_cross_attention_cast(eltype(q), result), ps.o_proj, st.o_proj)
    return y, (; q_proj, k_proj, v_proj, o_proj)
end
