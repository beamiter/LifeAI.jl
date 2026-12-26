using ConcreteStructs
using Lux: testmode
using MLDataDevices: cpu_device, get_device
using NNlib: sigmoid
using Random: AbstractRNG, randn

abstract type _AbstractTextToImagePipeline end

"""
    TextToImagePipeline(tokenizer, clip, denoiser, schedule; prediction_type=:epsilon,
                        vae=nothing, latent_mean=0, latent_std=1)

Configure inference with a byte or byte-BPE tokenizer, [`CLIP`](@ref) and
[`TextDiT`](@ref) or [`TextUNet`](@ref). Pass Lux parameters and states separately to
[`text_to_image`](@ref). Use the tokenizer, schedule and prediction type
used in training.

Pixel diffusion assumes training images in [-1, 1]. For latent diffusion,
pass a spatial VAE trained with Bernoulli reconstruction. The sampler then
works on standardized latents. Supply the training mean and standard
deviation as scalars, channel vectors or (1, 1, channels, 1) arrays.
"""
@concrete struct TextToImagePipeline <: _AbstractTextToImagePipeline
    tokenizer
    clip
    denoiser
    schedule
    prediction_type::Symbol
    vae
    latent_mean
    latent_std
end

function _text_latent_stat(value, channels, positive)
    valid(v) = v isa Real && !(v isa Bool) && isfinite(v) && (!positive || v > 0)
    if value isa Real
        valid(value) || throw(ArgumentError("invalid latent statistic"))
        return value
    end
    value isa AbstractArray{<:Real} || throw(ArgumentError("expected scalar or per-channel statistics"))
    size(value) in ((channels,), (1, 1, channels, 1)) ||
        throw(DimensionMismatch("expected one latent statistic per channel"))
    host = cpu_device()(value)
    all(valid, host) || throw(ArgumentError("latent statistics must be finite and std positive"))
    return reshape(copy(host), 1, 1, channels, 1)
end

function TextToImagePipeline(tokenizer::Union{ByteTokenizer,ByteBPETokenizer}, clip::CLIP,
                             denoiser::Union{TextDiT,TextUNet}, schedule::DiffusionSchedule;
                             prediction_type=:epsilon, vae=nothing, latent_mean=0, latent_std=1)
    return _build_text_pipeline(TextToImagePipeline, tokenizer, clip, denoiser, schedule,
                                prediction_type, vae, latent_mean, latent_std)
end

function _build_text_pipeline(P, tokenizer, clip, denoiser, schedule,
                              prediction_type, vae, latent_mean, latent_std)
    _ddpm_prediction_type(prediction_type)
    validate_diffusion_schedule(schedule)
    clip.d_model == denoiser.context_dim ||
        throw(DimensionMismatch("CLIP token width must equal the denoiser context width"))
    vocab_size(tokenizer) == clip.vocab_size ||
        throw(DimensionMismatch("tokenizer and CLIP vocabulary sizes differ"))
    clip_tokenize(tokenizer, ""; max_length=clip.max_length)
    channels = denoiser.in_channels
    if isnothing(vae)
        latent_mean == 0 && latent_std == 1 ||
            throw(ArgumentError("latent statistics require a VAE"))
    else
        vae isa VariationalAutoencoder || throw(ArgumentError("expected a spatial VAE"))
        vae.latent_shape == (denoiser.image_size..., channels) ||
            throw(DimensionMismatch("denoiser output must match the VAE latent shape"))
    end
    center = _text_latent_stat(latent_mean, channels, false)
    scale = _text_latent_stat(latent_std, channels, true)
    return P(tokenizer, clip, denoiser, schedule, prediction_type, vae, center, scale)
end

function _text_latent_transform(pipe, x)
    T = eltype(x)
    device = get_device(x)
    cast(v) = v isa Real ? T(v) : device(T.(v))
    center, scale = cast(pipe.latent_mean), cast(pipe.latent_std)
    all(isfinite, center) && all(s -> isfinite(s) && s > 0, scale) ||
        throw(ArgumentError("latent statistics cannot be represented in the sample precision"))
    return center, scale
end

function _text_image_pixels(pipe, x, ps, st)
    T = eltype(x)
    if isnothing(pipe.vae)
        return (x .+ one(T)) ./ T(2)
    end
    center, scale = _text_latent_transform(pipe, x)
    logits, _ = decode(pipe.vae, x .* scale .+ center, ps.vae, testmode(st.vae))
    return sigmoid.(logits)
end

"""
    text_to_image(rng, pipe, prompts, ps, st; sampler=:ddim, timesteps=nothing,
                  guidance_scale=1, negative_prompts=nothing, initial_noise=nothing)

Encode a string or batch of strings once and generate a batch of images in
[0, 1] (height, width, channels, batch). The parameter and state named tuples
must have `clip`, `denoiser`, and, for latent diffusion, `vae` fields.
Each model runs in test mode.

For guidance, use a scale other than 1. The baseline is the empty string
unless a shared negative prompt or one negative prompt per image is provided.
DDIM accepts a strictly decreasing vector of timesteps. DDPM always uses
the complete reverse schedule. Explicit initial noise makes DDIM independent
of the RNG and lets several prompts share the same starting point.
"""
function text_to_image(rng::AbstractRNG, pipe::_AbstractTextToImagePipeline, prompts, ps, st;
                       sampler=:ddim, timesteps=nothing, guidance_scale=1,
                       negative_prompts=nothing, initial_noise=nothing)
    sampler === :ddim || sampler === :ddpm || throw(ArgumentError("sampler must be :ddim or :ddpm"))
    sampler === :ddpm && !isnothing(timesteps) &&
        throw(ArgumentError("only DDIM supports skipped timesteps"))
    validate_diffusion_schedule(pipe.schedule)
    steps = if sampler === :ddim
        isnothing(timesteps) ? (length(pipe.schedule.betas):-1:1) :
                              _ddim_timesteps(pipe.schedule, timesteps)
    end
    _check_guidance_scale(guidance_scale)
    isone(guidance_scale) && !isnothing(negative_prompts) &&
        throw(ArgumentError("negative prompts have no effect at guidance_scale=1"))
    texts = _clip_prompts(prompts)
    batch = length(texts)
    shape = (pipe.denoiser.image_size..., pipe.denoiser.in_channels, batch)
    if !isnothing(initial_noise)
        _ddpm_tensor(initial_noise)
        size(initial_noise) == shape || throw(DimensionMismatch("expected initial noise of size $shape"))
        all(isfinite, initial_noise) || throw(ArgumentError("initial noise must be finite"))
    end
    encode_prompts(p) = first(clip_text_condition(pipe.clip, pipe.tokenizer, p, ps.clip, testmode(st.clip)))
    condition = encode_prompts(texts)
    negative = if !isone(guidance_scale)
        base = something(negative_prompts, "")
        negatives = base isa AbstractString ? fill(base, batch) : _clip_prompts(base)
        length(negatives) == batch || throw(DimensionMismatch("expected one negative prompt per image"))
        encode_prompts(negatives)
    end
    denoise = diffusion_denoiser(pipe.denoiser, ps.denoiser, st.denoiser;
                                  condition, negative_condition=negative, guidance_scale)
    device = get_device(condition.tokens)
    T = isnothing(initial_noise) ? eltype(condition.tokens) : eltype(initial_noise)
    isfinite(T(guidance_scale)) || throw(ArgumentError("guidance_scale overflows the input type"))
    noise = isnothing(initial_noise) ? device(randn(rng, T, shape)) : device(copy(initial_noise))
    clip_sample = isnothing(pipe.vae)
    x = if sampler === :ddim
        _ddim_reverse(pipe.schedule, denoise, noise, steps, pipe.prediction_type, clip_sample)
    else
        ddpm_sample(rng, pipe.schedule, denoise, noise; pipe.prediction_type, clip_sample)
    end
    all(isfinite, x) || throw(ArgumentError("non-finite diffusion sample"))
    pixels = _text_image_pixels(pipe, x, ps, st)
    all(isfinite, pixels) || throw(ArgumentError("non-finite decoded image"))
    return pixels
end
