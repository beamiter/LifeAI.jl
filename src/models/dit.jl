using Lux
using ConcreteStructs
using NNlib: swish
using Random: AbstractRNG, randn
using MLDataDevices: get_device, cpu_device
using ChainRulesCore: ignore_derivatives

# Fixed two-dimensional sine/cosine positions are state, not parameters.
# The fastest grid coordinate is the column, matching vit_patchify.
struct _DiTPosition <: AbstractLuxLayer
    grid::NTuple{2,Int}
    width::Int
end

LuxCore.initialparameters(::AbstractRNG, ::_DiTPosition) = (;)
LuxCore.parameterlength(::_DiTPosition) = 0

function LuxCore.initialstates(::AbstractRNG, layer::_DiTPosition)
    rows, cols = layer.grid
    n = layer.width ÷ 4
    table = Matrix{Float32}(undef, layer.width, rows * cols)
    frequencies = exp.((-log(10_000f0) / n) .* Float32.(0:n-1))
    for row in 0:rows-1, col in 0:cols-1, i in 1:n
        slot = row * cols + col + 1
        table[i, slot], table[n+i, slot] = sincos(col * frequencies[i])
        table[2n+i, slot], table[3n+i, slot] = sincos(row * frequencies[i])
    end
    return (; table)
end

(::_DiTPosition)(x, ps, st::NamedTuple) = (x .+ st.table, st)

_dit_zeros(rng, dims...) = zeros(Float32, dims...)
_dit_normal(rng, dims...) = 0.02f0 .* randn(rng, Float32, dims...)
_dit_zero_projection(d, out) = Dense(d, out; init_weight=_dit_zeros, init_bias=_dit_zeros)

# Each shift, scale or gate has shape (features, 1, batch) and broadcasts
# over the patches of its own example.
_dit_field(params, i) = view(params, :, i:i, :)
function _dit_modulate(x, params, first)
    shift = _dit_field(params, first)
    scale = _dit_field(params, first + 1)
    return x .* (one(eltype(x)) .+ scale) .+ shift
end

@concrete struct _DiTBlock <: AbstractLuxContainerLayer{(
    :norm1, :attn, :norm2, :mlp, :modulation,
)}
    norm1
    attn
    norm2
    mlp
    modulation
end

function (block::_DiTBlock)(input, ps, st::NamedTuple)
    x, condition = input
    params, modulation = block.modulation(condition, ps.modulation, st.modulation)
    fields = reshape(params, size(x, 1), 6, size(x, 3))
    n, norm1 = block.norm1(x, ps.norm1, st.norm1)
    a, attn = block.attn(_dit_modulate(n, fields, 1), ps.attn, st.attn)
    x = x .+ _dit_field(fields, 3) .* a
    n, norm2 = block.norm2(x, ps.norm2, st.norm2)
    h, mlp = block.mlp(_dit_modulate(n, fields, 4), ps.mlp, st.mlp)
    x = x .+ _dit_field(fields, 6) .* h
    return (x, condition), (; norm1, attn, norm2, mlp, modulation)
end

"""
    DiT(; image_size=32, patch_size=2, in_channels=4, d_model=256,
          num_heads=8, num_layers=6, mlp_ratio=4, time_dim=256,
          num_classes=nothing, norm_epsilon=1f-6)

Diffusion Transformer denoiser with full patch attention and adaLN-Zero.
Call `prediction, st = model((x, t), ps, st)` on a floating-point HWCB image
or latent batch. A positive integer timestep applies to the entire batch,
or pass a vector of timesteps. The prediction has the same shape as `x`.
Choose the prediction target in the diffusion objective.

Image and patch sizes may be integers or (height, width) pairs. `d_model`
must be divisible by both four (fixed 2D positions) and `num_heads`.
Set `num_classes=K` to enable `model((x, t, labels), ps, st)`. Pass one
integer or a vector of integers. Labels 1:K select classes, and 0 or an
omitted label selects a learned null embedding for classifier-free guidance.

Block modulation, final modulation and output projection start at zero.
Initially the residual blocks are identity maps and the prediction is zero.
"""
@concrete struct DiT <: AbstractLuxContainerLayer{(
    :patch_projection, :position, :time_embedding, :class_embedding, :blocks,
    :final_norm, :final_modulation, :head,
)}
    patch_projection
    position
    time_embedding
    class_embedding
    blocks
    final_norm
    final_modulation
    head
    image_size::NTuple{2,Int}
    patch_size::NTuple{2,Int}
    in_channels::Int
    d_model::Int
    num_heads::Int
    num_layers::Int
    time_dim::Int
    num_classes::Union{Int,Nothing}
end

function _dit_dimensions(;
    image_size, patch_size, in_channels, d_model, num_heads, num_layers, mlp_ratio,
    time_dim, norm_epsilon, num_classes=nothing, context_dim=nothing,
)
    image = _vit_size(image_size, "image_size")
    patch = _vit_size(patch_size, "patch_size")
    grid = _vit_grid(image, patch)
    channels = _transformer_positive_host_int(in_channels, "in_channels")
    width = _transformer_positive_host_int(d_model, "d_model")
    heads = _transformer_positive_host_int(num_heads, "num_heads")
    depth = _transformer_positive_host_int(num_layers, "num_layers")
    time = _transformer_positive_host_int(time_dim, "time_dim")
    classes = isnothing(num_classes) ? nothing :
        _transformer_positive_host_int(num_classes, "num_classes")
    time >= 2 || throw(ArgumentError("time_dim must be at least 2"))
    width % 4 == 0 || throw(ArgumentError("d_model must be divisible by 4 for 2D positions"))
    width % heads == 0 || throw(ArgumentError("d_model must be divisible by num_heads"))
    norm_epsilon isa Real && !(norm_epsilon isa Bool) &&
        0 < Float32(norm_epsilon) < Inf32 ||
        throw(ArgumentError("norm_epsilon must be finite and positive in Float32"))
    hidden = _resolve_mlp_hidden_dim(width, :gelu, mlp_ratio, nothing)

    # Check products before constructing the layer tuple. Each block has four
    # attention projections, six adaptive vectors and two MLP projections.
    pixels = big(patch[1]) * patch[2] * channels
    d = big(width)
    block_count = 10d * (d + 1) + hidden * (d + 1) + d * (big(hidden) + 1)
    if !isnothing(context_dim)
        # Query and output projections share the patch width, K/V use the text width.
        block_count += 2d * (d + context_dim + 2)
    end
    total = depth * block_count + d * (pixels + 1) + pixels * (d + 1) +
            d * (big(time) + 1) + 3d * (d + 1) +
            (isnothing(classes) ? 0 : d * (big(classes) + 1))
    max(total, d * grid[1] * grid[2]) <= typemax(Int) ||
        throw(ArgumentError("DiT dimensions exceed the host integer range"))

    norm = LayerNorm((width, 1); dims=1, affine=false, epsilon=Float32(norm_epsilon))
    return (; image, patch, grid, channels, width, heads, depth, time, classes, hidden,
              pixels=Int(pixels), norm)
end

function DiT(;
    image_size=32, patch_size=2, in_channels=4, d_model=256, num_heads=8,
    num_layers=6, mlp_ratio=4, time_dim=256, num_classes=nothing, norm_epsilon=1f-6,
)
    (; image, patch, grid, channels, width, heads, depth, time, classes, hidden, pixels, norm) =
        _dit_dimensions(; image_size, patch_size, in_channels, d_model, num_heads,
                         num_layers, mlp_ratio, time_dim, num_classes, norm_epsilon)
    block = _DiTBlock(
        norm, MultiHeadAttention(width, heads; use_bias=true, is_causal=false),
        norm, _make_mlp(width, hidden, :gelu, true, 0, 0, true),
        _dit_zero_projection(width, 6width),
    )
    time_embedding = Chain(
        Dense(time, width, swish; init_weight=_dit_normal, init_bias=_dit_zeros),
        Dense(width, width; init_weight=_dit_normal, init_bias=_dit_zeros),
    )
    class_embedding = isnothing(classes) ? NoOpLayer() :
        Embedding((classes + 1) => width; init_weight=_dit_normal)
    return DiT(
        Dense(pixels, width; init_bias=_dit_zeros), _DiTPosition(grid, width),
        time_embedding, class_embedding, Chain(ntuple(_ -> block, depth)...), norm,
        _dit_zero_projection(width, 2width), _dit_zero_projection(width, pixels),
        image, patch, channels, width, heads, depth, time, classes,
    )
end

function _dit_class_ids(labels, classes, x)
    return ignore_derivatives() do
        batch = size(x, 4)
        ids = if labels isa AbstractVector
            length(labels) == batch || throw(DimensionMismatch("expected one class ID per image"))
            cpu_device()(labels)
        else
            fill(isnothing(labels) ? 0 : labels, batch)
        end
        all(k -> k isa Integer && !(k isa Bool) && 0 <= k <= classes, ids) ||
            throw(ArgumentError("class IDs must be integers in 0:$classes"))
        return get_device(x)([k == 0 ? classes + 1 : Int(k) for k in ids])
    end
end

function _dit_time(model, images, times, ps, st)
    images isa AbstractArray{<:AbstractFloat} ||
        throw(ArgumentError("DiT expects floating-point images"))
    ndims(images) == 4 && size(images)[1:3] == (model.image_size..., model.in_channels) ||
        throw(DimensionMismatch("expected a HWCB batch matching the DiT image size and channels"))
    features = diffusion_timestep_embedding(times, model.time_dim, images)
    return model.time_embedding(features, ps.time_embedding, st.time_embedding)
end

function _dit_patches(model, images, ps, st)
    patches = vit_patchify(images, model.patch_size)
    x, patch_projection = model.patch_projection(patches, ps.patch_projection, st.patch_projection)
    x, position = model.position(x, ps.position, st.position)
    return x, patch_projection, position
end

function _dit_output(model, x, condition, ps, st)
    x, final_norm = model.final_norm(x, ps.final_norm, st.final_norm)
    params, final_modulation = model.final_modulation(condition, ps.final_modulation, st.final_modulation)
    fields = reshape(params, model.d_model, 2, size(x, 3))
    pixels, head = model.head(_dit_modulate(x, fields, 1), ps.head, st.head)
    prediction = vit_unpatchify(pixels, model.position.grid, model.patch_size)
    return prediction, final_norm, final_modulation, head
end

function (model::DiT)(input, ps, st::NamedTuple)
    input isa Tuple && length(input) in (2, 3) ||
        throw(ArgumentError("expected (x, t) or (x, t, labels)"))
    images, times = input
    labels = length(input) == 3 ? input[3] : nothing
    condition, time_embedding = _dit_time(model, images, times, ps, st)
    if isnothing(model.num_classes)
        isnothing(labels) || throw(ArgumentError("set num_classes to enable class conditioning"))
        class_embedding = st.class_embedding
    else
        ids = _dit_class_ids(labels, model.num_classes, images)
        classes, class_embedding = model.class_embedding(ids, ps.class_embedding, st.class_embedding)
        condition = condition .+ classes
    end
    # SiLU is shared by every adaptive projection, including the final one.
    condition = swish.(condition)
    x, patch_projection, position = _dit_patches(model, images, ps, st)
    (x, _), blocks = model.blocks((x, condition), ps.blocks, st.blocks)
    prediction, final_norm, final_modulation, head = _dit_output(model, x, condition, ps, st)
    return prediction, (; patch_projection, position, time_embedding, class_embedding,
                          blocks, final_norm, final_modulation, head)
end
