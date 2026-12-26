using Lux
using ConcreteStructs
using NNlib: upsample_bilinear
using Random: AbstractRNG, randn
using Statistics: mean

function _vit_size(value, name)
    pair = value isa Integer ? (value, value) : value
    pair isa Tuple && length(pair) == 2 || throw(ArgumentError(
        "$name must be a positive integer or a (height, width) pair",
    ))
    return (_transformer_positive_host_int(pair[1], name),
            _transformer_positive_host_int(pair[2], name))
end

function _vit_grid((h, w), (ph, pw))
    h % ph == 0 && w % pw == 0 || throw(DimensionMismatch(
        "image size $((h, w)) must be divisible by patch size $((ph, pw))",
    ))
    return (h ÷ ph, w ÷ pw)
end

function _vit_image_shape(images)
    ndims(images) in (3, 4) || throw(DimensionMismatch(
        "expected (height, width, channels) or (height, width, channels, batch)",
    ))
    isempty(images) && throw(ArgumentError("image dimensions and batch must be nonempty"))
    return size(images, 1), size(images, 2), size(images, 3), size(images, 4)
end

"""
    vit_patchify(images, patch_size)

Split HWC or HWCB images into non-overlapping patches. Return a tensor of
shape `(patch_height * patch_width * channels, num_patches, batch)`. Patches
run left to right, then top to bottom. Within each patch, flatten each
channel in the same row-major order before moving to the next channel.
Neither padding nor pixel normalization is applied.
"""
function vit_patchify(images::AbstractArray, patch_size)
    h, w, c, batch = _vit_image_shape(images)
    ph, pw = _vit_size(patch_size, "patch_size")
    rows, cols = _vit_grid((h, w), (ph, pw))
    return _vit_patches(images, ph, pw, rows, cols, c, batch)
end

function _vit_patches(images, ph, pw, rows, cols, c, batch)
    tiles = reshape(images, ph, rows, pw, cols, c, batch)
    ordered = permutedims(tiles, (3, 1, 5, 4, 2, 6))
    return reshape(ordered, ph * pw * c, rows * cols, batch)
end

"""
    vit_unpatchify(patches, grid_size, patch_size)

Invert [`vit_patchify`](@ref) in row-major patch order. The input has shape
`(patch_height * patch_width * channels, rows * cols, batch)`. The grid is
`(rows, cols)`. Return HWCB, retaining the batch axis for a single image.
"""
function vit_unpatchify(patches::AbstractArray, grid_size, patch_size)
    ndims(patches) == 3 || throw(DimensionMismatch("expected (patch features, tokens, batch)"))
    isempty(patches) && throw(ArgumentError("patches must be nonempty"))
    rows, cols = _vit_size(grid_size, "grid_size")
    ph, pw = _vit_size(patch_size, "patch_size")
    width, tokens, batch = size(patches)
    divrem(tokens, rows) == (cols, 0) ||
        throw(DimensionMismatch("grid does not match the number of patches"))
    width % ph == 0 && (width ÷ ph) % pw == 0 ||
        throw(DimensionMismatch("patch features must be a multiple of the patch area"))
    channels = width ÷ ph ÷ pw
    tiles = reshape(patches, pw, ph, channels, cols, rows, batch)
    return reshape(permutedims(tiles, (2, 5, 1, 4, 3, 6)), rows * ph, cols * pw, channels, batch)
end

struct _ViTEmbeddings <: AbstractLuxLayer
    width::Int
    grid::NTuple{2,Int}
end

function LuxCore.initialparameters(rng::AbstractRNG, layer::_ViTEmbeddings)
    return (;
        cls_token=0.02f0 .* randn(rng, Float32, layer.width, 1, 1),
        position=0.02f0 .* randn(rng, Float32, layer.width, 1 + prod(layer.grid)),
    )
end

LuxCore.parameterlength(layer::_ViTEmbeddings) = layer.width * (2 + prod(layer.grid))

# The first position belongs to CLS. The spatial table has the column index
# varying fastest, even when the new grid has the same number of patches.
function _vit_positions(position, (rows, cols), (new_rows, new_cols))
    (rows, cols) == (new_rows, new_cols) && return position
    spatial = reshape(permutedims(position[:, 2:end]), cols, rows, size(position, 1), 1)
    resized = upsample_bilinear(spatial; size=(new_cols, new_rows), align_corners=false)
    return hcat(position[:, 1:1], permutedims(reshape(resized, new_cols * new_rows, :)))
end

function (layer::_ViTEmbeddings)(input, ps, st::NamedTuple)
    patches, grid = input
    cls = repeat(ps.cls_token, 1, 1, size(patches, 3))
    positions = _vit_positions(ps.position, layer.grid, grid)
    return cat(cls, patches; dims=2) .+ positions, st
end

"""
    VisionTransformer(; image_size=224, patch_size=16, in_channels=3,
        d_model=768, num_heads=12, num_layers=12, num_classes=1000,
        mlp_ratio=4, pool=:cls, embedding_dropout=0, norm_epsilon=1f-6,
        interpolate_positions=false)

Trainable pre-norm Vision Transformer (ViT-B/16 by default). Pass image and
patch sizes as integers or `(height, width)` pairs. Call `Lux.setup(rng, model)`,
then `logits, st = model(images, ps, st)` on floating-point HWC or HWCB images.
Outputs are unnormalized scores with shape `(num_classes, batch)`, including
a singleton batch dimension for a single image.

Set `num_classes=nothing` to return pooled features directly. Pooling uses
the class token (`:cls`) or averages only the patch tokens (`:mean`).
Use [`vit_features`](@ref) for the full sequence. With
`interpolate_positions=true`, other patch-aligned image sizes are accepted
by bilinearly resizing the learned patch positions while preserving CLS.
"""
@concrete struct VisionTransformer <: AbstractLuxContainerLayer{(
    :patch_projection, :embeddings, :dropout, :blocks, :final_norm, :head,
)}
    patch_projection
    embeddings
    dropout
    blocks
    final_norm
    head
    image_size::NTuple{2,Int}
    patch_size::NTuple{2,Int}
    in_channels::Int
    d_model::Int
    num_heads::Int
    num_layers::Int
    num_classes::Union{Int,Nothing}
    pool::Symbol
    interpolate_positions::Bool
end

function VisionTransformer(;
    image_size=224, patch_size=16, in_channels=3, d_model=768, num_heads=12,
    num_layers=12, num_classes=1000, mlp_ratio=4, pool=:cls,
    embedding_dropout=0, norm_epsilon=1f-6, interpolate_positions::Bool=false,
)
    image = _vit_size(image_size, "image_size")
    patch = _vit_size(patch_size, "patch_size")
    grid = _vit_grid(image, patch)
    channels = _transformer_positive_host_int(in_channels, "in_channels")
    width = _transformer_positive_host_int(d_model, "d_model")
    heads = _transformer_positive_host_int(num_heads, "num_heads")
    depth = _transformer_positive_host_int(num_layers, "num_layers")
    classes = isnothing(num_classes) ? nothing :
        _transformer_positive_host_int(num_classes, "num_classes")
    width % heads == 0 || throw(ArgumentError("d_model must be divisible by num_heads"))
    pool === :cls || pool === :mean || throw(ArgumentError("pool must be :cls or :mean"))
    embedding_dropout isa Real && !(embedding_dropout isa Bool) &&
        0 <= embedding_dropout < 1 && Float32(embedding_dropout) < 1 ||
        throw(ArgumentError("embedding_dropout must be in [0, 1)"))
    norm_epsilon isa Real && !(norm_epsilon isa Bool) &&
        0 < Float32(norm_epsilon) < Inf32 ||
        throw(ArgumentError("norm_epsilon must be finite and positive in Float32"))

    block = TransformerBlock(width, heads; mlp_ratio, use_bias=true, is_causal=false,
                             norm_epsilon)
    # Check products before allocating a layer tuple or a parameter array.
    pixels = big(patch[1]) * patch[2] * channels
    tokens = big(grid[1]) * grid[2] + 1
    projection = width * (pixels + 1)
    embeddings = width * (tokens + 1) # position table and CLS
    encoder = big(depth) * LuxCore.parameterlength(block) + 2 * big(width)
    classifier = (big(width) + 1) * something(classes, 0)
    total = projection + embeddings + encoder + classifier
    total <= typemax(Int) || throw(ArgumentError("ViT parameter count exceeds host range"))

    return VisionTransformer(
        Dense(Int(pixels), width), _ViTEmbeddings(width, grid),
        Dropout(Float32(embedding_dropout)), Chain(ntuple(_ -> block, depth)...),
        _make_norm(width, :layernorm, norm_epsilon),
        isnothing(classes) ? NoOpLayer() : Dense(width, classes),
        image, patch, channels, width, heads, depth, classes, pool, interpolate_positions,
    )
end

"""
    features, st = vit_features(model, images, ps, st)

Run the encoder without the classification head. Return final-normalized
`features.tokens` of shape `(d_model, 1 + rows * cols, batch)`, the pooled
matrix `features.pooled` of shape `(d_model, batch)`, and `features.grid_size`
as `(rows, cols)`. The first token is CLS. Thread the returned Lux state
through training, or use `Lux.testmode(st)` for deterministic inference.
"""
function vit_features(model::VisionTransformer, images::AbstractArray, ps, st::NamedTuple)
    h, w, c, batch = _vit_image_shape(images)
    eltype(images) <: AbstractFloat || throw(ArgumentError(
        "ViT expects floating-point images, convert and normalize pixels before calling",
    ))
    c == model.in_channels || throw(DimensionMismatch(
        "expected $(model.in_channels) channels, received $c",
    ))
    model.interpolate_positions || (h, w) == model.image_size ||
        throw(DimensionMismatch("expected image size $(model.image_size), received $((h, w))"))
    grid = _vit_grid((h, w), model.patch_size)
    patches = _vit_patches(images, model.patch_size..., grid..., c, batch)
    x, projection = model.patch_projection(patches, ps.patch_projection, st.patch_projection)
    x, embeddings = model.embeddings((x, grid), ps.embeddings, st.embeddings)
    x, dropout = model.dropout(x, ps.dropout, st.dropout)
    x, blocks = model.blocks(x, ps.blocks, st.blocks)
    tokens, final_norm = model.final_norm(x, ps.final_norm, st.final_norm)
    pooled = model.pool === :cls ? tokens[:, 1, :] :
        dropdims(mean(view(tokens, :, 2:size(tokens, 2), :); dims=2); dims=2)
    state = (; patch_projection=projection, embeddings, dropout, blocks, final_norm, head=st.head)
    return (; tokens, pooled, grid_size=grid), state
end

function (model::VisionTransformer)(images::AbstractArray, ps, st::NamedTuple)
    features, state = vit_features(model, images, ps, st)
    output, head = model.head(features.pooled, ps.head, state.head)
    return output, merge(state, (; head))
end
