using Lux
using ConcreteStructs
using Random: AbstractRNG, randn
using ChainRulesCore: ignore_derivatives
using MLDataDevices: cpu_device, get_device
using NNlib: gather, logsoftmax

struct _CLIPScale <: AbstractLuxLayer
    initial_log_scale::Float32
end

LuxCore.initialparameters(::AbstractRNG, layer::_CLIPScale) =
    (; log_scale=Float32[layer.initial_log_scale])
LuxCore.parameterlength(::_CLIPScale) = 1

function (::_CLIPScale)(similarities, ps, st::NamedTuple)
    # Bound the exponent before exponentiating so a large update stays finite.
    T = eltype(similarities)
    scale = exp.(min.(T.(ps.log_scale), log(T(100))))
    return similarities .* scale, st
end

_clip_init_token(rng, dims...) = 0.02f0 .* randn(rng, Float32, dims...)
_clip_init_position(rng, dims...) = 0.01f0 .* randn(rng, Float32, dims...)

"""
    CLIP(; vocab_size, max_length, image_size=32, patch_size=4, in_channels=3,
           d_model=64, num_heads=4, num_layers=2, embed_dim=32, mlp_ratio=4,
           temperature=0.07f0, norm_epsilon=1f-5)

A trainable contrastive image-text model. The vision branch uses a ViT CLS
token and the causal text branch pools the final valid token. Both project
into the same unit-normalized space. The learned inverse temperature starts
at `1 / temperature` and is capped at 100.

Call `out, st = model((images, ids, mask), ps, st)` with HWC or HWCB images
and right-padded (length, batch) integer IDs and boolean validity mask.
`out.logits[i, j]` scores image i against text j. Image and text counts may
differ for retrieval. Use [`clip_loss`](@ref) for aligned minibatches.
"""
@concrete struct CLIP <: AbstractLuxContainerLayer{(
    :vision, :token_embedding, :position_embedding, :blocks, :final_norm,
    :image_projection, :text_projection, :temperature,
)}
    vision
    token_embedding
    position_embedding
    blocks
    final_norm
    image_projection
    text_projection
    temperature
    vocab_size::Int
    max_length::Int
    d_model::Int
    embed_dim::Int
end

function CLIP(;
    vocab_size, max_length, image_size=32, patch_size=4, in_channels=3,
    d_model=64, num_heads=4, num_layers=2, embed_dim=32, mlp_ratio=4,
    temperature=0.07f0, norm_epsilon=1f-5,
)
    vocab = _transformer_positive_host_int(vocab_size, "vocab_size")
    limit = _transformer_positive_host_int(max_length, "max_length")
    dim = _transformer_positive_host_int(embed_dim, "embed_dim")
    temperature isa Real && !(temperature isa Bool) && 0 < Float32(temperature) < Inf32 ||
        throw(ArgumentError("temperature must be finite and positive in Float32"))
    vision = VisionTransformer(; image_size, patch_size, in_channels, d_model, num_heads,
                               num_layers, mlp_ratio, norm_epsilon, num_classes=nothing)
    width = vision.d_model
    block = TransformerBlock(width, vision.num_heads; mlp_ratio, norm_epsilon,
                             is_causal=true, use_bias=true)
    tables = big(width) * (big(vocab) + limit)
    projections = 2 * big(width) * dim
    text = big(vision.num_layers) * LuxCore.parameterlength(block) + 2 * big(width)
    tables + projections + text + LuxCore.parameterlength(vision) + 1 <= typemax(Int) ||
        throw(ArgumentError("CLIP parameter count exceeds host range"))
    return CLIP(
        vision, Embedding(vocab => width; init_weight=_clip_init_token),
        Embedding(limit => width; init_weight=_clip_init_position),
        Chain(ntuple(_ -> block, vision.num_layers)...),
        _make_norm(width, :layernorm, norm_epsilon),
        Dense(width, dim; use_bias=false), Dense(width, dim; use_bias=false),
        _CLIPScale(-log(Float32(temperature))), vocab, limit, width, dim,
    )
end

# Normalize and form logits in at least Float32. A zero vector stays zero.
function _clip_normalize(projected)
    T = promote_type(Float32, eltype(projected))
    x = T.(projected)
    return x ./ sqrt.(max.(sum(abs2, x; dims=1), eps(T)^2))
end

"""
    clip_encode_image(model, images, ps, st)

Return `(embedding, st)` with one normalized column per image. The shape
is `(model.embed_dim, batch)`. The text tower is not evaluated.
"""
function clip_encode_image(model::CLIP, images, ps, st::NamedTuple)
    images isa AbstractArray{<:AbstractFloat} && isconcretetype(eltype(images)) ||
        throw(ArgumentError("CLIP images must be floating-point arrays"))
    features, vision = model.vision(images, ps.vision, st.vision)
    projected, image_projection = model.image_projection(
        features, ps.image_projection, st.image_projection)
    return _clip_normalize(projected), merge(st, (; vision, image_projection))
end

function _clip_inputs(model, ids, mask, weight)
    return ignore_derivatives() do
        ids isa AbstractMatrix{<:Integer} && !(eltype(ids) <: Bool) ||
            throw(ArgumentError("ids must be a matrix of integer token IDs"))
        mask isa AbstractMatrix{Bool} || throw(ArgumentError("mask must be a boolean matrix"))
        axes(ids) == axes(mask) || throw(DimensionMismatch("ids and mask must have equal axes"))
        Base.require_one_based_indexing(ids, mask)
        isempty(ids) && throw(ArgumentError("text inputs must be nonempty"))
        n, batch = size(ids)
        n <= model.max_length || throw(DimensionMismatch("text exceeds max_length"))
        host_ids, valid = cpu_device()(ids), cpu_device()(mask)
        all(i -> !(i isa Bool) && 1 <= i <= model.vocab_size, host_ids) ||
            throw(ArgumentError("token IDs must be in 1:$(model.vocab_size)"))
        lengths = vec(sum(valid; dims=1))
        all(>(0), lengths) || throw(ArgumentError("each text must have a valid token"))
        all(valid .== ((1:n) .<= reshape(lengths, 1, batch))) ||
            throw(ArgumentError("mask must indicate contiguous right padding"))
        device = get_device(weight)
        last = lengths .+ n .* (0:batch-1)
        return device(Int.(host_ids)), device(collect(1:n)), device(Array(valid)), device(last)
    end
end

"""
    clip_encode_text(model, ids, mask, ps, st)

Return `((; tokens, embedding), st)`. Token IDs (including padding) must
be in `1:model.vocab_size`. The boolean mask is true for a nonempty prefix
in each column and false for the padding that follows. Causal attention
keeps the valid prefix independent of padding. Put the end-of-text token
at its last valid position for CLIP pooling.

`tokens` holds final-normalized contextual features of shape
`(model.d_model, length, batch)` with padded positions zeroed. Use these
with the same mask for cross-attention. The retrieval `embedding` has
shape `(model.embed_dim, batch)`.
"""
function clip_encode_text(model::CLIP, ids, mask, ps, st::NamedTuple)
    indices, positions, valid, last = _clip_inputs(model, ids, mask, ps.token_embedding.weight)
    content, token_embedding = model.token_embedding(indices, ps.token_embedding, st.token_embedding)
    position, position_embedding = model.position_embedding(
        positions, ps.position_embedding, st.position_embedding)
    x, blocks = model.blocks(content .+ position, ps.blocks, st.blocks)
    x, final_norm = model.final_norm(x, ps.final_norm, st.final_norm)
    tokens = ifelse.(reshape(valid, 1, size(valid)...), x, zero(eltype(x)))
    pooled = gather(reshape(tokens, model.d_model, :), last)
    projected, text_projection = model.text_projection(
        pooled, ps.text_projection, st.text_projection)
    embedding = _clip_normalize(projected)
    state = merge(st, (; token_embedding, position_embedding, blocks, final_norm, text_projection))
    return (; tokens, embedding), state
end

function (model::CLIP)(input, ps, st::NamedTuple)
    input isa Tuple && length(input) == 3 || throw(ArgumentError("expected (images, ids, mask)"))
    images, ids, mask = input
    image_embedding, state = clip_encode_image(model, images, ps, st)
    text, state = clip_encode_text(model, ids, mask, ps, state)
    similarities = transpose(image_embedding) * text.embedding
    logits, temperature = model.temperature(similarities, ps.temperature, state.temperature)
    return (; logits, image_embedding, text_embedding=text.embedding, tokens=text.tokens),
           merge(state, (; temperature))
end

"""
    clip_loss(logits)

Symmetric image-to-text and text-to-image mean cross entropy for a square
matrix of scores. The diagonal contains the matched pairs. Prefer at least
two distinct pairs per batch, since a singleton has no negative examples.
"""
function clip_loss(logits)
    logits isa AbstractMatrix{<:AbstractFloat} && isconcretetype(eltype(logits)) ||
        throw(ArgumentError("CLIP scores must be a floating-point matrix"))
    n, m = size(logits)
    n == m || throw(DimensionMismatch("contrastive loss requires paired images and texts"))
    n > 0 || throw(ArgumentError("empty contrastive batch"))
    T = promote_type(Float32, eltype(logits))
    scores = T.(logits)
    diag = ignore_derivatives(() -> get_device(scores)(collect(1:n+1:n*n)))
    rows = gather(vec(logsoftmax(scores; dims=2)), diag)
    cols = gather(vec(logsoftmax(scores; dims=1)), diag)
    return -(sum(rows) + sum(cols)) / (2n)
end
