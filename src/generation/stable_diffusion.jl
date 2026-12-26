using ChainRulesCore: ignore_derivatives
using ConcreteStructs
using Lux: testmode
using MLDataDevices: cpu_device, get_device
using Random: AbstractRNG, rand, randn
using Statistics: mean

"""
    StableDiffusion(tokenizer, clip, vae, denoiser, schedule;
                    prediction_type=:epsilon, latent_mean=0, latent_std=1)

A Stable Diffusion-style latent pipeline with a frozen [`CLIP`](@ref) text
encoder, a spatial [`VAE`](@ref) trained with Bernoulli reconstruction, and
a trainable [`TextUNet`](@ref). Lux parameters and states remain separate
named tuples with `clip`, `vae`, and `denoiser` fields.

[`latent_diffusion_batch`](@ref) trains on `(z - latent_mean) / latent_std`.
[`text_to_image`](@ref) inverts this transform before decoding. A fixed
multiplicative scale `s` is equivalent to `latent_mean=0, latent_std=inv(s)`.
This configures LifeAI models and does not load external checkpoints.
"""
@concrete struct StableDiffusion <: _AbstractTextToImagePipeline
    tokenizer
    clip
    denoiser
    schedule
    prediction_type::Symbol
    vae
    latent_mean
    latent_std
end

function StableDiffusion(tokenizer::Union{ByteTokenizer,ByteBPETokenizer}, clip::CLIP,
                         vae::VariationalAutoencoder, denoiser::TextUNet,
                         schedule::DiffusionSchedule; prediction_type=:epsilon,
                         latent_mean=0, latent_std=1)
    return _build_text_pipeline(StableDiffusion, tokenizer, clip, denoiser, schedule,
                                prediction_type, vae, latent_mean, latent_std)
end

@concrete struct _LatentDiffusionCache
    mean
    logvar
    tokens
    mask
end
Base.length(cache::_LatentDiffusionCache) = size(cache.mean, 4)

"""
    latent_diffusion_cache(pipe, images, captions, ps, st; truncate=false)

Encode a nonempty HWCB batch of images in [0, 1] and one caption per image.
The cache stores the unscaled VAE posterior mean and log variance, and CLIP
features and masks with one extra column for the empty prompt. Both encoders
run in test mode outside differentiation. No random numbers are consumed.

Reuse this cache with the same data, tokenizer, and frozen encoders. Rebuild
it when they change. Latent normalization, sampling, prompt dropout and
diffusion noise are deliberately deferred until training batch preparation.
"""
function latent_diffusion_cache(pipe::StableDiffusion, images, captions, ps, st;
                                truncate::Bool=false)
    return ignore_derivatives() do
        _ddpm_tensor(images)
        _ae_check_shape(images, pipe.vae.input_shape)
        texts = _clip_prompts(captions)
        length(texts) == size(images, 4) ||
            throw(DimensionMismatch("expected one caption per image"))
        all(x -> 0 <= x <= 1, images) ||
            throw(ArgumentError("images must be finite and in [0, 1]"))
        # A single padded batch gives positive and empty prompts identical axes.
        text, _ = clip_text_condition(pipe.clip, pipe.tokenizer, [texts; ""], ps.clip,
                                      testmode(st.clip); truncate)
        posterior, _ = encode(pipe.vae, images, ps.vae, testmode(st.vae))
        all(isfinite, posterior.mean) && all(isfinite, posterior.logvar) &&
            all(isfinite, text.tokens) || throw(ArgumentError("non-finite frozen encoder output"))
        _LatentDiffusionCache(posterior.mean, posterior.logvar, text.tokens, text.mask)
    end
end

"""
    latent_diffusion_stats(cache; sample_posterior=false, min_std=1f-5)

Compute per-channel population statistics over spatial and batch axes.
Accept a cache, a raw HWCB latent tensor, or an iterator of either. When
`sample_posterior=true`, include the expected posterior variance using the
cached log variances, without drawing noise. Fit on training images only.
The returned `(; latent_mean, latent_std)` can be passed as keywords to
[`StableDiffusion`](@ref).
"""
function latent_diffusion_stats(data; sample_posterior::Bool=false, min_std=1f-5)
    min_std isa Real && !(min_std isa Bool) && 0 < min_std < Inf ||
        throw(ArgumentError("min_std must be finite and positive"))
    single = data isa Union{_LatentDiffusionCache,AbstractArray{<:AbstractFloat}}
    batches = single ? (data,) : data
    applicable(iterate, batches) || throw(ArgumentError("expected latent calibration data"))
    count = 0
    center = m2 = nothing
    dims = (1, 2, 4)
    for batch in batches
        cached = batch isa _LatentDiffusionCache
        sample_posterior && !cached &&
            throw(ArgumentError("posterior calibration needs cached log variances"))
        x = cached ? batch.mean : batch
        _ddpm_tensor(x)
        ndims(x) == 4 || throw(DimensionMismatch("expected HWCB latent tensors"))
        T = promote_type(Float32, eltype(x))
        values = T.(x)
        n = length(x) ÷ size(x, 3)
        local_center = mean(values; dims)
        local_m2 = sum(abs2, values .- local_center; dims)
        if sample_posterior
            local_m2 .+= sum(exp.(T.(batch.logvar)); dims)
        end
        # Combine populations without concatenating the dataset or subtracting
        # nearly equal raw second moments. Transfer only channel statistics.
        μ, ss = cpu_device()(local_center), cpu_device()(local_m2)
        if count == 0
            center, m2 = μ, ss
        else
            size(center) == size(μ) || throw(DimensionMismatch("different latent channel counts"))
            delta = μ .- center
            fraction = T(n) / (count + n)
            center = center .+ fraction .* delta
            m2 = m2 .+ ss .+ (fraction * count) .* abs2.(delta)
        end
        count += n
    end
    count > 0 || throw(ArgumentError("expected nonempty calibration data"))
    floor_std = eltype(center)(min_std)
    0 < floor_std < Inf || throw(ArgumentError("min_std outside latent precision"))
    scale = max.(sqrt.(m2 ./ count), floor_std)
    all(isfinite, center) && all(isfinite, scale) ||
        throw(ArgumentError("non-finite latent statistics"))
    return (; latent_mean=center, latent_std=scale)
end

"""
    latent_diffusion_batch(rng, pipe, images, captions, ps, st; truncate=false, ...)
    latent_diffusion_batch(rng, pipe, cache; indices=nothing,
                           conditioning_dropout=0, sample_posterior=false)

Prepare training data for `ddpm_loss(pipe.denoiser, batch, ps.denoiser,
st.denoiser; condition=batch.condition)`. Returns `noisy`, `target`,
`timesteps`, `noise`, `condition`, standardized `clean` latents and a Boolean
`dropped` vector. `indices` may reorder or repeat examples in a cache.

The supplied RNG controls posterior sampling, DDPM timesteps and noise,
then independent replacement of captions with the empty prompt. Dropout
probabilities zero and one consume no additional random numbers.
"""
function latent_diffusion_batch(rng::AbstractRNG, pipe::StableDiffusion, images,
                                captions, ps, st; truncate::Bool=false, kwargs...)
    cache = latent_diffusion_cache(pipe, images, captions, ps, st; truncate)
    return latent_diffusion_batch(rng, pipe, cache; kwargs...)
end

function latent_diffusion_batch(rng::AbstractRNG, pipe::StableDiffusion,
                                cache::_LatentDiffusionCache; indices=nothing,
                                conditioning_dropout=0, sample_posterior::Bool=false)
    return ignore_derivatives() do
        p = conditioning_dropout
        p isa Real && !(p isa Bool) && 0 <= p <= 1 ||
            throw(ArgumentError("conditioning_dropout must be in [0, 1]"))
        validate_diffusion_schedule(pipe.schedule)
        _ae_check_shape(cache.mean, pipe.vae.latent_shape)
        size(cache.tokens, 1) == pipe.clip.d_model && size(cache.tokens, 2) <= pipe.clip.max_length ||
            throw(DimensionMismatch("cache does not match text encoder dimensions"))
        n = length(cache)
        ids = if isnothing(indices)
            collect(1:n)
        else
            indices isa AbstractVector{<:Integer} && !(eltype(indices) <: Bool) &&
                !isempty(indices) || throw(ArgumentError("indices must be a nonempty integer vector"))
            host = cpu_device()(indices)
            all(i -> !(i isa Bool) && 1 <= i <= n, host) || throw(BoundsError(cache, indices))
            Int.(host)
        end
        select(x) = isnothing(indices) ? x : x[:, :, :, get_device(x)(ids)]
        μ = select(cache.mean)
        center, scale = _text_latent_transform(pipe, μ)
        z = if sample_posterior
            noise = get_device(μ)(randn(rng, eltype(μ), size(μ)))
            reparameterize(μ, select(cache.logvar), noise)
        else
            μ
        end
        clean = (z .- center) ./ scale
        all(isfinite, clean) || throw(ArgumentError("non-finite standardized latents"))
        batch = ddpm_training_batch(rng, pipe.schedule, clean; pipe.prediction_type)
        dropped = iszero(p) || isone(p) ? fill(isone(p), length(ids)) :
                  rand(rng, length(ids)) .< p
        columns = ifelse.(dropped, n + 1, ids)
        tokens = cache.tokens[:, :, get_device(cache.tokens)(columns)]
        mask = cache.mask[:, columns]
        return (; batch..., condition=(; tokens, mask), clean, dropped)
    end
end
