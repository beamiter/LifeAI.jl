using Lux
using ConcreteStructs
using NNlib: swish

@concrete struct _TextDiTBlock <: AbstractLuxContainerLayer{(
    :norm1, :attn, :cross_norm, :cross_attn, :norm2, :mlp, :modulation,
)}
    norm1
    attn
    cross_norm
    cross_attn
    norm2
    mlp
    modulation
end

function (block::_TextDiTBlock)(input, ps, st::NamedTuple)
    x, time, text = input
    params, modulation = block.modulation(time, ps.modulation, st.modulation)
    fields = reshape(params, size(x, 1), 6, size(x, 3))
    # Residual gains start near one so that the text, image and time paths
    # all receive gradients at the first optimization step.
    n, norm1 = block.norm1(x, ps.norm1, st.norm1)
    a, attn = block.attn(_dit_modulate(n, fields, 1), ps.attn, st.attn)
    x = x .+ (one(eltype(x)) .+ _dit_field(fields, 3)) .* a

    n, cross_norm = block.cross_norm(x, ps.cross_norm, st.cross_norm)
    h, cross_attn = block.cross_attn((n, text.tokens, text.mask), ps.cross_attn, st.cross_attn)
    x = x .+ h

    n, norm2 = block.norm2(x, ps.norm2, st.norm2)
    h, mlp = block.mlp(_dit_modulate(n, fields, 4), ps.mlp, st.mlp)
    x = x .+ (one(eltype(x)) .+ _dit_field(fields, 6)) .* h
    return (x, time, text), (; norm1, attn, cross_norm, cross_attn, norm2, mlp, modulation)
end

"""
    TextDiT(; context_dim, image_size=32, patch_size=2, in_channels=4, d_model=256,
              num_heads=8, num_layers=6, mlp_ratio=4, time_dim=256, norm_epsilon=1f-6)

Diffusion Transformer for text-conditioned image or latent denoising.
Call `prediction, st = model((x, t, text), ps, st)` with a floating-point HWCB
batch and one positive timestep or a vector of timesteps. The prediction
has the same shape as `x`. Image and patch sizes can be integers or pairs.

Pass a named tuple `text = (; tokens, mask)`. Contextual token features have
shape `(context_dim, length, batch)`. The Boolean mask has shape
`(length, batch)` with true for visible tokens. Use `nothing` for an
unpadded context. For classifier-free guidance, encode an empty prompt with
valid special tokens. Each example needs at least one visible token.

Each block uses bidirectional patch self-attention, masked cross-attention
to text, and a feed-forward layer. Timestep modulation controls the image
branches. The output projection uses small random weights.
"""
@concrete struct TextDiT <: AbstractLuxContainerLayer{(
    :patch_projection, :position, :time_embedding, :blocks, :final_norm,
    :final_modulation, :head,
)}
    patch_projection
    position
    time_embedding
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
    context_dim::Int
end

function TextDiT(;
    context_dim, image_size=32, patch_size=2, in_channels=4, d_model=256, num_heads=8,
    num_layers=6, mlp_ratio=4, time_dim=256, norm_epsilon=1f-6,
)
    context = _transformer_positive_host_int(context_dim, "context_dim")
    (; image, patch, grid, channels, width, heads, depth, time, hidden, pixels, norm) =
        _dit_dimensions(; image_size, patch_size, in_channels, d_model, num_heads,
                         num_layers, mlp_ratio, time_dim, norm_epsilon, context_dim=context)
    block = _TextDiTBlock(
        norm, MultiHeadAttention(width, heads; use_bias=true, is_causal=false),
        norm, CrossAttention(width, context, heads),
        norm, _make_mlp(width, hidden, :gelu, true, 0, 0, true),
        Dense(width, 6width; init_weight=_dit_normal, init_bias=_dit_zeros),
    )
    return TextDiT(
        Dense(pixels, width; init_bias=_dit_zeros), _DiTPosition(grid, width),
        Chain(Dense(time, width, swish), Dense(width, width, swish)),
        Chain(ntuple(_ -> block, depth)...), norm,
        Dense(width, 2width; init_bias=_dit_zeros),
        Dense(width, pixels; init_weight=_dit_normal, init_bias=_dit_zeros),
        image, patch, channels, width, heads, depth, time, context,
    )
end

function (model::TextDiT)(input, ps, st::NamedTuple)
    input isa Tuple && length(input) == 3 ||
        throw(ArgumentError("expected (images, timesteps, text)"))
    images, times, text = input
    text isa NamedTuple && haskey(text, :tokens) && haskey(text, :mask) ||
        throw(ArgumentError("expected text conditioning with tokens and mask"))
    time, time_embedding = _dit_time(model, images, times, ps, st)
    x, patch_projection, position = _dit_patches(model, images, ps, st)
    (x, _, _), blocks = model.blocks((x, time, text), ps.blocks, st.blocks)
    prediction, final_norm, final_modulation, head = _dit_output(model, x, time, ps, st)
    return prediction, (; patch_projection, position, time_embedding, blocks,
                          final_norm, final_modulation, head)
end
