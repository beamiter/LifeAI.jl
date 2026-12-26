using Lux
using Random: AbstractRNG
import Optimisers, Zygote

function _sd_step_count(n, name)
    n isa Integer && !(n isa Bool) && 0 <= n <= typemax(Int) ||
        throw(ArgumentError("$name must be a nonnegative integer"))
    return Int(n)
end

function _sd_lr(x)
    x isa Real && !(x isa Bool) && 0 < Float32(x) < Inf32 ||
        throw(ArgumentError("learning rates must be finite and positive in Float32"))
    return Float32(x)
end

function _sd_train_phase(rng, data, batch_size, phase, steps, lr, ps, st, prepare, objective, progress)
    losses = Float64[]
    iszero(steps) && return ps, st, losses
    st = Lux.trainmode(st)
    opt = Optimisers.setup(Optimisers.Adam(lr), ps)
    # A singleton has no negative pair for the contrastive loss.
    drop_last = phase === :clip && length(data) % batch_size == 1
    shuffle = length(data) > batch_size
    for epoch in 1:steps
        for ids in image_caption_indices(rng, data; batch_size, drop_last, shuffle)
            batch = prepare(ids)
            (loss, next), gradients = Zygote.withgradient(ps) do params
                objective(batch, params, st)
            end
            isfinite(loss) || throw(ArgumentError("non-finite $phase loss at step $(length(losses)+1)"))
            opt, ps = Optimisers.update(opt, ps, only(gradients))
            st = next
            push!(losses, loss)
            step = length(losses)
            isnothing(progress) || progress((; phase, epoch, step, steps, loss))
            step == steps && return ps, st, losses
        end
    end
    error("no training batches for $phase")
end

"""
    train_stable_diffusion(rng, pipe, data; batch_size=4, ps=nothing, st=nothing,
        vae_steps=100, clip_steps=40, diffusion_steps=160, vae_lr=0.005f0,
        clip_lr=0.003f0, learning_rate=0.003f0, beta=0.003f0, conditioning_dropout=0.1,
        sample_posterior=false, calibrate=true, truncate=false, progress=nothing)

Train a small [`StableDiffusion`](@ref) model on an [`ImageCaptionDataset`](@ref)
with CPU minibatches and Adam. First fit the Bernoulli VAE and CLIP, then
freeze both and train the text-conditioned U-Net. Step counts are optimizer
updates. For contrastive training use at least two distinct pairs per batch.
A single-batch dataset reuses decoded pixels and frozen features. Larger
datasets decode only the current batch, including during calibration.

Returns `(; pipe, ps, st, losses)`. Use the returned pipeline for inference
because calibration sets its latent statistics. To fine-tune, pass both
`ps` and `st` from an existing model. This starts a fresh optimizer and
defaults to freezing the two encoders and keeping the original statistics.
Retraining the VAE re-enables calibration by default. Set `calibrate=true`
to refit statistics on a new training set even if both encoders are frozen.
`progress`, if given, receives `(; phase, epoch, step, steps, loss)`.
"""
function train_stable_diffusion(rng::AbstractRNG, pipe::StableDiffusion, data::ImageCaptionDataset;
        batch_size=4, ps=nothing, st=nothing, vae_steps=isnothing(ps) ? 100 : 0,
        clip_steps=isnothing(ps) ? 40 : 0, diffusion_steps=160,
        vae_lr=0.005f0, clip_lr=0.003f0, learning_rate=0.003f0, beta=0.003f0,
        conditioning_dropout=0.1, sample_posterior::Bool=false,
        calibrate::Bool=isnothing(ps) || vae_steps != 0, truncate::Bool=false, progress=nothing)
    isnothing(ps) == isnothing(st) || throw(ArgumentError("provide both ps and st"))
    n = min(_transformer_positive_host_int(batch_size, "batch_size"), length(data))
    n > 0 || throw(ArgumentError("expected a nonempty training set"))
    vae_steps = _sd_step_count(vae_steps, "vae_steps")
    clip_steps = _sd_step_count(clip_steps, "clip_steps")
    diffusion_steps = _transformer_positive_host_int(diffusion_steps, "diffusion_steps")
    clip_steps > 0 && n < 2 && throw(ArgumentError("CLIP training needs at least two pairs"))
    rates = map(_sd_lr, (vae_lr, clip_lr, learning_rate))
    weight = _latent_beta(beta, Float32)
    conditioning_dropout isa Real && !(conditioning_dropout isa Bool) && 0 <= conditioning_dropout <= 1 ||
        throw(ArgumentError("conditioning_dropout must be a probability"))
    pipe.vae.input_shape == (data.image_size..., 3) ||
        throw(DimensionMismatch("the VAE must match the dataset's RGB image size"))
    if clip_steps > 0
        vision = pipe.clip.vision
        vision.image_size == data.image_size && vision.in_channels == 3 ||
            throw(DimensionMismatch("the CLIP vision tower must match the RGB training images"))
    end
    if !truncate
        for (i, caption) in enumerate(data.captions)
            length(encode(pipe.tokenizer, caption)) <= pipe.clip.max_length - 2 ||
                throw(ArgumentError("caption $i exceeds CLIP max_length including BOS and EOS"))
        end
    end
    if isnothing(ps)
        vp, vs = Lux.setup(rng, pipe.vae)
        cp, cs = Lux.setup(rng, pipe.clip)
        dp, ds = Lux.setup(rng, pipe.denoiser)
    else
        vp, vs = ps.vae, st.vae
        cp, cs = ps.clip, st.clip
        dp, ds = ps.denoiser, st.denoiser
    end

    full = n == length(data) ? image_caption_batch(data) : nothing
    read_batch(ids) = isnothing(full) ? image_caption_batch(data, ids) : full
    function vae_objective(batch, params, state)
        out, next = pipe.vae(batch.images, params, state)
        return vae_loss(out, batch.images; likelihood=:bernoulli, beta=weight).loss, next
    end
    vp, vs, vae_losses = _sd_train_phase(rng, data, n, :vae, vae_steps, rates[1],
                                          vp, vs, read_batch, vae_objective, progress)
    function clip_inputs(ids)
        batch = read_batch(ids)
        text = clip_tokenize(pipe.tokenizer, batch.captions; max_length=pipe.clip.max_length, truncate)
        return (batch.images, text.ids, text.mask)
    end
    function clip_objective(batch, params, state)
        out, next = pipe.clip(batch, params, state)
        return clip_loss(out.logits), next
    end
    cp, cs, clip_losses = _sd_train_phase(rng, data, n, :clip, clip_steps, rates[2],
                                          cp, cs, clip_inputs, clip_objective, progress)

    function encode_batch(ids)
        batch = read_batch(ids)
        return latent_diffusion_cache(pipe, batch.images, batch.captions,
            (; vae=vp, clip=cp), (; vae=vs, clip=cs); truncate)
    end
    cache = isnothing(full) ? nothing : encode_batch(1:n)
    function calibration_batch(ids)
        sample_posterior && return encode_batch(ids)
        posterior, _ = encode(pipe.vae, read_batch(ids).images, vp, Lux.testmode(vs))
        return posterior.mean
    end
    trained = if calibrate
        batches = isnothing(cache) ?
            (calibration_batch(ids) for ids in Iterators.partition(1:length(data), n)) : cache
        stats = latent_diffusion_stats(batches; sample_posterior)
        StableDiffusion(pipe.tokenizer, pipe.clip, pipe.vae, pipe.denoiser, pipe.schedule;
                        pipe.prediction_type, stats...)
    else
        pipe
    end
    function diffusion_inputs(ids)
        frozen = isnothing(cache) ? encode_batch(ids) : cache
        return latent_diffusion_batch(rng, trained, frozen; conditioning_dropout, sample_posterior)
    end
    diffusion_objective(batch, params, state) =
        ddpm_loss(trained.denoiser, batch, params, state; batch.condition)
    dp, ds, diffusion_losses = _sd_train_phase(rng, data, n, :diffusion, diffusion_steps, rates[3],
                                                dp, ds, diffusion_inputs, diffusion_objective, progress)
    return (; pipe=trained, ps=(; vae=vp, clip=cp, denoiser=dp),
            st=(; vae=vs, clip=cs, denoiser=ds),
            losses=(; vae=vae_losses, clip=clip_losses, diffusion=diffusion_losses))
end
