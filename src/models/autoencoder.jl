using Lux
using ConcreteStructs
using NNlib: gelu

"""
    Autoencoder(input_size, latent_dim; hidden_dims, activation=gelu)

A deterministic Lux autoencoder. Use an integer input size for dense layers
with (features, batch) input, or (height, width, channels) for convolutional
layers with HWCB input. Each convolutional stage halves both spatial axes.
The latent dimension specifies the number of features or latent channels.
Call `model(x, ps, st)` for a reconstruction, or use `encode` and `decode`
separately. The decoder has a linear output.
"""
@concrete struct Autoencoder <: AbstractLuxContainerLayer{(:encoder, :decoder)}
    encoder
    decoder
    input_shape
    latent_shape
end

"""
    VariationalAutoencoder(input_size, latent_dim; hidden_dims, activation=gelu)
    VAE(input_size, latent_dim; kwargs...)

Diagonal Gaussian VAE for vectors or images. Vector hidden widths default to
(64, 32). Image hidden channels default to (16, 32). Both image dimensions
must be divisible by two for each stage. Log variance is clamped to [-20, 20].

`output, st = model(x, ps, st)` returns `output.reconstruction` (raw decoder
values), `output.latent`, `output.mean` and `output.logvar`. Training samples
the posterior. Use `Lux.testmode(st)` to decode the mean or pass `noise=ε`
for an explicit draw. See [`vae_loss`](@ref) and [`sample_vae`](@ref).
"""
@concrete struct VariationalAutoencoder <: AbstractLuxContainerLayer{(
    :encoder, :mean_head, :logvar_head, :sampler, :decoder,
)}
    encoder
    mean_head
    logvar_head
    sampler
    decoder
    input_shape
    latent_shape
end

const VAE = VariationalAutoencoder

function _ae_layers(input_size, latent_dim, hidden_dims, activation, nheads)
    image = input_size isa Tuple
    input_size isa Integer || (image && length(input_size) == 3) ||
        throw(ArgumentError("input_size must be a feature count or (height, width, channels)"))
    shape = map(v -> _transformer_positive_host_int(v, "input_size"),
                image ? input_size : (input_size,))
    latent = _transformer_positive_host_int(latent_dim, "latent_dim")
    widths = isnothing(hidden_dims) ? (image ? (16, 32) : (64, 32)) : hidden_dims
    widths isa Union{Tuple,AbstractVector} && !isempty(widths) ||
        throw(ArgumentError("hidden_dims must contain at least one width"))
    hidden = map(v -> _transformer_positive_host_int(v, "hidden_dims"), Tuple(widths))
    dims = (last(shape), hidden...)
    h, w = image ? (shape[1], shape[2]) : (1, 1)
    # Check shapes and products before constructing parameterized layers.
    count = big(0)
    for (a, b) in zip(dims, hidden)
        if image
            iseven(h) && iseven(w) || throw(DimensionMismatch(
                "height and width must both be even at each downsampling stage"))
            h, w = h ÷ 2, w ÷ 2
        end
        count += 2 * big(a) * b * (image ? 16 : 1) + a + b
    end
    bottleneck = big(last(hidden)) * latent
    count += nheads * (bottleneck + latent) + bottleneck + last(hidden)
    max(count, prod(big.(shape)), big(h) * w * latent) <= typemax(Int) ||
        throw(ArgumentError("autoencoder dimensions exceed the host integer range"))

    down = map(eachindex(hidden)) do i
        image ? Conv((4, 4), dims[i] => dims[i+1], activation; stride=2, pad=1) :
            Dense(dims[i] => dims[i+1], activation)
    end
    up = map(reverse(eachindex(hidden))) do i
        act = i == 1 ? identity : activation
        image ? ConvTranspose((4, 4), dims[i+1] => dims[i], act; stride=2, pad=1) :
            Dense(dims[i+1] => dims[i], act)
    end
    project(a, b, act) = image ? Conv((1, 1), a => b, act) : Dense(a => b, act)
    projection = project(last(hidden), latent, identity)
    decoder = Chain(project(latent, last(hidden), activation), up...)
    latent_shape = image ? (h, w, latent) : (latent,)
    return Chain(down...), projection, decoder, shape, latent_shape
end

function Autoencoder(input_size, latent_dim; hidden_dims=nothing, activation=gelu)
    encoder, projection, decoder, input, latent =
        _ae_layers(input_size, latent_dim, hidden_dims, activation, 1)
    return Autoencoder(Chain(encoder, projection), decoder, input, latent)
end

function VariationalAutoencoder(input_size, latent_dim; hidden_dims=nothing, activation=gelu)
    encoder, projection, decoder, input, latent =
        _ae_layers(input_size, latent_dim, hidden_dims, activation, 2)
    # Lux initializes the two heads independently with the same architecture.
    return VariationalAutoencoder(encoder, projection, projection, GaussianSampler(),
                                  decoder, input, latent)
end

function _ae_check_shape(x, expected)
    _latent_array(x, "autoencoder input")
    Base.front(size(x)) == expected || throw(DimensionMismatch(
        "expected shape $expected followed by a batch dimension, received $(size(x))"))
    return nothing
end

"""Encode a batch to deterministic latents and return the updated Lux state."""
function encode(model::Autoencoder, x, ps, st::NamedTuple)
    _ae_check_shape(x, model.input_shape)
    latent, encoder = model.encoder(x, ps.encoder, st.encoder)
    return latent, merge(st, (; encoder))
end

"""Compute posterior `(; mean, logvar)` without sampling or advancing the RNG."""
function encode(model::VariationalAutoencoder, x, ps, st::NamedTuple)
    _ae_check_shape(x, model.input_shape)
    hidden, encoder = model.encoder(x, ps.encoder, st.encoder)
    μ, mean_head = model.mean_head(hidden, ps.mean_head, st.mean_head)
    raw, logvar_head = model.logvar_head(hidden, ps.logvar_head, st.logvar_head)
    bound = eltype(raw)(20)
    logvar = clamp.(raw, -bound, bound)
    return (; mean=μ, logvar), merge(st, (; encoder, mean_head, logvar_head))
end

"""Decode a latent batch to raw predictions and return the updated Lux state."""
function decode(model::Union{Autoencoder,VariationalAutoencoder}, latent, ps, st::NamedTuple)
    _ae_check_shape(latent, model.latent_shape)
    prediction, decoder = model.decoder(latent, ps.decoder, st.decoder)
    return prediction, merge(st, (; decoder))
end

function (model::Autoencoder)(x, ps, st::NamedTuple)
    latent, next = encode(model, x, ps, st)
    return decode(model, latent, ps, next)
end

function (model::VariationalAutoencoder)(x, ps, st::NamedTuple; noise=nothing)
    posterior, encoded = encode(model, x, ps, st)
    (; mean, logvar) = posterior
    input = isnothing(noise) ? (mean, logvar) : (mean, logvar, noise)
    latent, sampler = model.sampler(input, ps.sampler, encoded.sampler)
    reconstruction, next = decode(model, latent, ps, merge(encoded, (; sampler)))
    return (; reconstruction, latent, mean, logvar), next
end

"""
    predictions, st = sample_vae(model, ps, st; batch_size=1)

Draw standard-normal latents from the sampler state and decode them. This
explicit prior draw advances the RNG even in test mode. As with `decode`,
apply sigmoid to the predictions for a Bernoulli decoder.
"""
function sample_vae(model::VariationalAutoencoder, ps, st::NamedTuple; batch_size=1)
    n = _transformer_positive_host_int(batch_size, "batch_size")
    max(prod(model.latent_shape), prod(model.input_shape)) <= typemax(Int) ÷ n ||
        throw(ArgumentError("sample batch dimensions exceed host range"))
    shape = (model.latent_shape..., n)
    noise, sampler = _latent_noise(ps.mean_head.weight, shape, st.sampler)
    return decode(model, noise, ps, merge(st, (; sampler)))
end
