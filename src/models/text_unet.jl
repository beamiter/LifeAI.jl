using Lux
using ConcreteStructs
using NNlib: swish

# The shared U-Net recursion passes the same (time, text) pair through each
# resolution. Every encoder skip and every decoder stage can read the text.
@concrete struct _TextUNetBlock <: AbstractLuxContainerLayer{(
    :residual, :spatial, :norm, :cross_attn,
)}
    residual
    spatial
    norm
    cross_attn
end

function (block::_TextUNetBlock)((x, condition), ps, st::NamedTuple)
    time, text = condition
    h, residual = block.residual((x, time), ps.residual, st.residual)
    height, width, channels, batch = size(h)
    # Columns vary fastest, as in the fixed 2D position table.
    queries = reshape(permutedims(h, (3, 2, 1, 4)), channels, width * height, batch)
    queries, spatial = block.spatial(queries, ps.spatial, st.spatial)
    q, norm = block.norm(queries, ps.norm, st.norm)
    context, cross_attn = block.cross_attn((q, text.tokens, text.mask), ps.cross_attn, st.cross_attn)
    y = permutedims(reshape(queries .+ context, channels, width, height, batch), (3, 2, 1, 4))
    return y, (; residual, spatial, norm, cross_attn)
end

"""
    TextUNet(; context_dim, image_size=32, in_channels=4, base_channels=32,
               channel_mults=(1, 2), time_dim=4 * base_channels, groups=1, num_heads=4)

Text-conditioned U-Net for diffusion in pixel or VAE latent space. Pass
`prediction, st = model((x, t, condition), ps, st)` with floating-point HWCB
input, a positive timestep or per-image timestep vector, and a named tuple
`(; tokens, mask)` from [`clip_text_condition`](@ref). Text tokens have shape
`(context_dim, length, batch)`. Supply a Boolean mask of shape `(length, batch)`
with true for visible positions, or `nothing` for an unpadded sequence.

The output shape matches the input. Every resolution has time-modulated
convolutional residual blocks and masked spatial cross-attention. Only the
bottleneck applies full spatial self-attention. The image size can be a
scalar or (height, width) pair, measured in the denoiser input space.
Each spatial extent must be divisible by `2^(length(channel_mults)-1)`.
Each channel width must be divisible by `groups` and `num_heads`. The
bottleneck width must be divisible by four for fixed 2D positions.
"""
@concrete struct TextUNet <: AbstractLuxContainerLayer{(:time, :input, :core, :output)}
    time
    input
    core
    output
    image_size::NTuple{2,Int}
    in_channels::Int
    context_dim::Int
    base_channels::Int
    channel_mults
    time_dim::Int
    groups::Int
    num_heads::Int
end

function TextUNet(; context_dim, image_size=32, in_channels=4, base_channels=32,
                  channel_mults=(1, 2), time_dim=nothing, groups=1, num_heads=4)
    image = _vit_size(image_size, "image_size")
    context = _transformer_positive_host_int(context_dim, "context_dim")
    heads = _transformer_positive_host_int(num_heads, "num_heads")
    (; channels, base, mults, d, g, widths, count) =
        _unet_dimensions(in_channels, base_channels, channel_mults, time_dim, groups)
    factor = 1 << (length(widths) - 1)
    all(n -> n % factor == 0, image) ||
        throw(DimensionMismatch("both spatial dimensions must be divisible by $factor"))
    all(w -> w % heads == 0, widths) ||
        throw(ArgumentError("num_heads must divide each U-Net channel width"))

    # One spatial Transformer in the bottleneck. Cross-attention and its
    # pre-normalization are present twice elsewhere, once per branch.
    last(widths) % 4 == 0 ||
        throw(ArgumentError("bottleneck width must be divisible by four for 2D positions"))
    spatial = Chain(
        _DiTPosition((image[1] ÷ factor, image[2] ÷ factor), last(widths)),
        TransformerBlock(last(widths), heads; use_bias=true, is_causal=false, mlp_ratio=2),
    )
    count += LuxCore.parameterlength(spatial)
    for (i, width) in enumerate(widths)
        w = big(width)
        count += (i == length(widths) ? 1 : 2) * 2w * (w + context + 3)
    end
    max(count, big(image[1]) * image[2] * max(channels, maximum(widths))) <= typemax(Int) ||
        throw(ArgumentError("TextUNet dimensions exceed the host integer range"))

    block(i, o, deepest) = _TextUNetBlock(
        _unet_residual(i, o, d, g),
        deepest ? spatial : NoOpLayer(),
        _make_norm(o, :layernorm, 1f-5),
        CrossAttention(o, context, heads),
    )
    width = first(widths)
    return TextUNet(
        Chain(Dense(d => d, swish), Dense(d => d, swish)),
        Conv((3, 3), channels => width; pad=1),
        _unet_level(widths, block),
        Chain(GroupNorm(width, g, swish), Conv((3, 3), width => channels; pad=1)),
        image, channels, context, base, mults, d, g, heads,
    )
end

function (model::TextUNet)(input, ps, st::NamedTuple)
    input isa Tuple && length(input) == 3 ||
        throw(ArgumentError("expected (images, timesteps, text)"))
    x, t, text = input
    x isa AbstractArray{<:AbstractFloat} ||
        throw(ArgumentError("TextUNet expects floating-point images"))
    ndims(x) == 4 && size(x)[1:3] == (model.image_size..., model.in_channels) ||
        throw(DimensionMismatch("expected a HWCB batch matching the TextUNet size and channels"))
    text isa NamedTuple && haskey(text, :tokens) && haskey(text, :mask) ||
        throw(ArgumentError("expected text conditioning with tokens and mask"))
    return _unet_forward(model, x, t, text, ps, st)
end
