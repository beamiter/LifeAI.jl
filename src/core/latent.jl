using NNlib: softplus
using Lux
using ChainRulesCore: ignore_derivatives
using MLDataDevices: get_device
using Random: AbstractRNG, Xoshiro, randn

function _latent_array(x, name)
    x isa AbstractArray{<:AbstractFloat} || throw(ArgumentError(
        "$name must be a floating-point array"))
    ndims(x) >= 2 || throw(DimensionMismatch("$name requires a trailing batch axis"))
    isempty(x) && throw(ArgumentError("$name must be nonempty"))
    return nothing
end

function _latent_pair(x, y)
    _latent_array(x, "first input")
    _latent_array(y, "second input")
    axes(x) == axes(y) || throw(DimensionMismatch("latent operands must have identical axes"))
    return nothing
end

"""
    reparameterize(μ, logvar, noise)

Draw a diagonal Gaussian sample using explicit standard-normal noise. All
arrays must have identical axes, with batch last. The second argument is the
log variance, not the log standard deviation.
"""
function reparameterize(μ, logvar, noise)
    _latent_pair(μ, logvar)
    _latent_pair(μ, noise)
    return μ .+ exp.(logvar .* eltype(logvar)(0.5)) .* noise
end

# Sum independent coordinates within a sample before reducing the batch.
function _latent_reduce(values, reduction)
    reduction === :mean && return sum(values) / size(values, ndims(values))
    reduction === :sum && return sum(values)
    reduction === :none && return vec(sum(values; dims=1:(ndims(values) - 1)))
    throw(ArgumentError("reduction must be :mean, :sum or :none"))
end

"""
    gaussian_kl(μ, logvar; reduction=:mean)

KL divergence from a diagonal Gaussian to the unit normal. Sum all coordinates
per sample, then average over the batch (`:mean`), sum it (`:sum`), or return
one value per sample (`:none`). Use `expm1` near unit variance.
"""
function gaussian_kl(μ, logvar; reduction=:mean)
    _latent_pair(μ, logvar)
    terms = abs2.(μ) .+ (expm1.(logvar) .- logvar)
    return _latent_reduce(terms, reduction) ./ eltype(terms)(2)
end

"""
    reconstruction_loss(prediction, target; likelihood=:gaussian, reduction=:mean)

Unit-variance Gaussian negative log likelihood without the constant (half
squared error), or Bernoulli negative log likelihood from raw logits for
targets in [0, 1]. Both use the batch reduction of [`gaussian_kl`](@ref).
"""
function reconstruction_loss(prediction, target; likelihood=:gaussian, reduction=:mean)
    _latent_pair(prediction, target)
    if likelihood === :gaussian
        return _latent_reduce(abs2.(prediction .- target), reduction) ./ eltype(prediction)(2)
    elseif likelihood === :bernoulli
        all(t -> 0 <= t <= 1, target) || throw(ArgumentError(
            "Bernoulli targets must be in [0, 1]"))
        # Each softplus is stable at large magnitudes. This form also avoids
        # subtracting nearly equal numbers for confident positive predictions.
        terms = target .* softplus.(-prediction) .+ (1 .- target) .* softplus.(prediction)
        return _latent_reduce(terms, reduction)
    end
    throw(ArgumentError("likelihood must be :gaussian or :bernoulli"))
end

function _latent_beta(beta, T)
    beta isa Real && !(beta isa Bool) && isfinite(beta) && beta >= 0 ||
        throw(ArgumentError("beta must be a finite nonnegative number"))
    weight = convert(T, beta)
    isfinite(weight) || throw(ArgumentError("beta is too large for the loss precision"))
    return weight
end

"""
    vae_loss(output, target; beta=1, likelihood=:gaussian, reduction=:mean)

Return `(; loss, reconstruction, kl)` from a [`VariationalAutoencoder`](@ref)
forward pass. The minimized objective is reconstruction + beta * KL. For
`likelihood=:bernoulli`, pass the decoder output directly as logits.
"""
function vae_loss(output, target; beta=1, likelihood=:gaussian, reduction=:mean)
    reconstruction = reconstruction_loss(output.reconstruction, target; likelihood, reduction)
    kl = gaussian_kl(output.mean, output.logvar; reduction)
    size(output.mean, ndims(output.mean)) == size(target, ndims(target)) ||
        throw(DimensionMismatch("posterior and reconstruction batch sizes differ"))
    weight = _latent_beta(beta, eltype(kl))
    return (; loss=reconstruction .+ weight .* kl, reconstruction, kl)
end

"""
    GaussianSampler()

Lux layer taking `(mean, logvar)`. In training mode it draws noise from its
own Lux RNG state. Reusing the original state replays the draw. In test mode
it returns the mean. A third input `(mean, logvar, noise)` overrides either
mode without consuming the RNG.
"""
struct GaussianSampler <: AbstractLuxLayer end

LuxCore.initialparameters(::AbstractRNG, ::GaussianSampler) = (;)
LuxCore.initialstates(rng::AbstractRNG, ::GaussianSampler) =
    (; rng=Xoshiro(rand(rng, UInt64)), training=Val(true))
LuxCore.parameterlength(::GaussianSampler) = 0

function _latent_noise(reference, shape, st)
    # Only the random draw is constant for AD. The reparameterization
    # that uses it must still propagate gradients to both posterior heads.
    return ignore_derivatives() do
        rng = copy(st.rng)
        noise = get_device(reference)(randn(rng, eltype(reference), shape))
        noise, (; rng, st.training)
    end
end

function (::GaussianSampler)(input::Tuple, ps, st::NamedTuple)
    length(input) in (2, 3) || throw(ArgumentError("expected (mean, logvar[, noise])"))
    μ, logvar = input
    if length(input) == 3
        return reparameterize(μ, logvar, input[3]), st
    end
    _latent_pair(μ, logvar)
    st.training === Val(false) && return μ, st
    noise, next = _latent_noise(μ, size(μ), st)
    return reparameterize(μ, logvar, noise), next
end
