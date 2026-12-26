using Lux
using ConcreteStructs
using NNlib: swish

# A spatial residual branch with per-example feature-wise time modulation.
@concrete struct _UNetResidual <: AbstractLuxContainerLayer{(
    :pre, :norm, :condition, :post, :skip,
)}
    pre
    norm
    condition
    post
    skip
end

function _unet_residual(input, output, time_dim, groups)
    return _UNetResidual(
        Chain(GroupNorm(input, groups, swish), Conv((3, 3), input => output; pad=1)),
        GroupNorm(output, groups; affine=false),
        Dense(time_dim => 2 * output),
        Conv((3, 3), output => output; pad=1),
        input == output ? NoOpLayer() : Conv((1, 1), input => output),
    )
end

function (block::_UNetResidual)((x, time), ps, st::NamedTuple)
    h, pre = block.pre(x, ps.pre, st.pre)
    h, norm = block.norm(h, ps.norm, st.norm)
    modulation, condition = block.condition(time, ps.condition, st.condition)
    channels, batch = size(h, 3), size(h, 4)
    scale = reshape(view(modulation, 1:channels, :), 1, 1, channels, batch)
    shift = reshape(view(modulation, (channels + 1):(2 * channels), :), 1, 1, channels, batch)
    h = swish.(h .* (1 .+ scale) .+ shift)
    h, post = block.post(h, ps.post, st.post)
    residual, skip = block.skip(x, ps.skip, st.skip)
    return h .+ residual, (; pre, norm, condition, post, skip)
end

# Each level owns its skip tensor for the duration of this forward pass.
# The deepest level is a single residual block with the same call signature.
@concrete struct _UNetLevel <: AbstractLuxContainerLayer{(
    :encoder, :down, :inner, :up, :decoder,
)}
    encoder
    down
    inner
    up
    decoder
end

function _unet_level(widths, block)
    w = first(widths)
    length(widths) == 1 && return block(w, w, true)
    deeper = widths[2]
    return _UNetLevel(
        block(w, w, false),
        Conv((4, 4), w => deeper; stride=2, pad=1),
        _unet_level(Base.tail(widths), block),
        ConvTranspose((4, 4), deeper => w; stride=2, pad=1),
        block(2 * w, w, false),
    )
end

function (level::_UNetLevel)((x, time), ps, st::NamedTuple)
    local_features, encoder = level.encoder((x, time), ps.encoder, st.encoder)
    h, down = level.down(local_features, ps.down, st.down)
    h, inner = level.inner((h, time), ps.inner, st.inner)
    h, up = level.up(h, ps.up, st.up)
    joined = cat(local_features, h; dims=3)
    y, decoder = level.decoder((joined, time), ps.decoder, st.decoder)
    return y, (; encoder, down, inner, up, decoder)
end

"""
    UNet(; in_channels=1, base_channels=32, channel_mults=(1, 2),
           time_dim=4 * base_channels, groups=1)

A trainable, timestep-conditioned U-Net denoiser for diffusion models.
Call `prediction, st = model((x, t), ps, st)` on a floating-point tensor
of shape `(height, width, channels, batch)`. The time input is a positive
integer or a vector of one positive integer per example. The output has the
same shape as `x` and no output activation.

Each entry of `channel_mults` selects a resolution with that multiple of
`base_channels`. Every width must be divisible by `groups`. Height and
width must both be divisible by `2^(length(channel_mults) - 1)`. Residual
blocks apply GroupNorm and SiLU with learned time-dependent scale and shift.
Encoder features rejoin the decoder by channel concatenation.
"""
@concrete struct UNet <: AbstractLuxContainerLayer{(:time, :input, :core, :output)}
    time
    input
    core
    output
    in_channels::Int
    base_channels::Int
    channel_mults
    time_dim::Int
    groups::Int
end

function _unet_dimensions(in_channels, base_channels, channel_mults, time_dim, groups)
    channels = _transformer_positive_host_int(in_channels, "in_channels")
    base = _transformer_positive_host_int(base_channels, "base_channels")
    d = _transformer_positive_host_int(
        isnothing(time_dim) ? 4 * big(base) : time_dim, "time_dim")
    d >= 2 || throw(ArgumentError("time_dim must be at least two"))
    g = _transformer_positive_host_int(groups, "groups")
    channel_mults isa Union{Tuple,AbstractVector} && 2 <= length(channel_mults) < 8 * sizeof(Int) ||
        throw(ArgumentError("channel_mults must specify at least two representable resolutions"))
    mults = map(m -> _transformer_positive_host_int(m, "channel_mults"), Tuple(channel_mults))
    widths = map(m -> _transformer_positive_host_int(big(base) * m, "channel width"), mults)
    all(w -> w % g == 0, widths) ||
        throw(ArgumentError("groups must divide each U-Net channel width"))

    # Check the total before passing any doubled channel count to Lux.
    first_width = big(first(widths))
    count = 2 * big(d) * (big(d) + 1) + (18 * first_width + 1) * channels + 3 * first_width
    for i in eachindex(widths)
        w = big(widths[i])
        count += 18w^2 + 6w + 2w * d # same-width residual
        if i < length(widths)
            next = widths[i+1]
            count += 32w * next + w + next # downsample and upsample
            count += 29w^2 + 9w + 2w * d # concatenation and residual projection
        end
    end
    count <= typemax(Int) || throw(ArgumentError("U-Net parameter count exceeds host range"))

    return (; channels, base, mults, d, g, widths, count)
end

function UNet(; in_channels=1, base_channels=32, channel_mults=(1, 2),
              time_dim=nothing, groups=1)
    (; channels, base, mults, d, g, widths) =
        _unet_dimensions(in_channels, base_channels, channel_mults, time_dim, groups)
    width = first(widths)
    block(i, o, _) = _unet_residual(i, o, d, g)
    return UNet(
        Chain(Dense(d => d, swish), Dense(d => d, swish)),
        Conv((3, 3), channels => width; pad=1),
        _unet_level(widths, block),
        Chain(GroupNorm(width, g, swish), Conv((3, 3), width => channels; pad=1)),
        channels, base, mults, d, g,
    )
end

function (model::UNet)(input, ps, st::NamedTuple)
    input isa Tuple && length(input) == 2 || throw(ArgumentError("expected (images, timesteps)"))
    x, t = input
    x isa AbstractArray{<:AbstractFloat} ||
        throw(ArgumentError("U-Net expects floating-point images"))
    ndims(x) == 4 && size(x, 3) == model.in_channels ||
        throw(DimensionMismatch("expected HWCB input with $(model.in_channels) channels"))
    isempty(x) && throw(ArgumentError("U-Net input must be nonempty"))
    factor = 1 << (length(model.channel_mults) - 1)
    size(x, 1) % factor == 0 && size(x, 2) % factor == 0 ||
        throw(DimensionMismatch("both spatial dimensions must be divisible by $factor"))
    return _unet_forward(model, x, t, nothing, ps, st)
end

function _unet_forward(model, x, t, text, ps, st)
    embedding = diffusion_timestep_embedding(t, model.time_dim, x)
    time_features, time = model.time(embedding, ps.time, st.time)
    h, input_state = model.input(x, ps.input, st.input)
    condition = isnothing(text) ? time_features : (time_features, text)
    h, core = model.core((h, condition), ps.core, st.core)
    y, output = model.output(h, ps.output, st.output)
    return y, (; time, input=input_state, core, output)
end
