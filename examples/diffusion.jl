# Run on CPU with julia --project=. examples/diffusion.jl
module DiffusionExample

using LifeAI: UNet, DiT, VAE, encode, decode, cosine_diffusion_schedule,
    ddpm_training_batch, ddpm_loss, ddpm_sample, ddim_sample, diffusion_denoiser
using Lux
using NNlib: sigmoid
using Random: Xoshiro, randn
using Statistics: mean, std
import Optimisers, Zygote
include("autoencoders.jl")

bar_classes(x) = [isodd(i) ? 1 : 2 for i in axes(x, 4)]

function train(rng, model, schedule, clean, heldout, steps; prediction_type, conditional=false)
    ps, st = Lux.setup(rng, model)
    opt = Optimisers.setup(Optimisers.Adam(0.003f0), ps)
    # Freeze validation times and noise so both scores measure the same task.
    probe = ddpm_training_batch(rng, schedule, heldout; prediction_type)
    classes = conditional ? bar_classes(clean) : nothing
    probe_labels = conditional ? bar_classes(heldout) : nothing
    score(p, s) = first(ddpm_loss(model, probe, p, Lux.testmode(s); labels=probe_labels))
    before = score(ps, st)
    for _ in 1:steps
        batch = ddpm_training_batch(rng, schedule, clean; prediction_type)
        # Train the null embedding alongside the horizontal/vertical labels.
        labels = isnothing(classes) ? nothing :
            ifelse.(rand(rng, Float32, length(classes)) .< 0.15f0, 0, classes)
        (_, st), gradients = Zygote.withgradient(ps) do params
            ddpm_loss(model, batch, params, st; labels)
        end
        opt, ps = Optimisers.update(opt, ps, only(gradients))
    end
    after = score(ps, st)
    println(nameof(typeof(model)), " held-out ", prediction_type, " MSE ", before, " -> ", after)
    return (; ps, st, before, after)
end

function main(; steps=60)
    rng = Xoshiro(177)
    images = AutoencoderExample.bars(rng, 32)
    heldout = AutoencoderExample.bars(rng, 16)
    schedule = cosine_diffusion_schedule(16)

    # Pixel-space epsilon prediction and the complete stochastic reverse chain.
    unet = UNet(; base_channels=4, time_dim=8)
    pixels = train(rng, unet, schedule, 2f0 .* images .- 1f0, 2f0 .* heldout .- 1f0,
                   steps; prediction_type=:epsilon)
    predict_noise = diffusion_denoiser(unet, pixels.ps, pixels.st)
    x = ddpm_sample(rng, schedule, predict_noise, randn(rng, Float32, 8, 8, 1, 4);
                    clip_sample=true)
    pixel_samples = (x .+ 1f0) ./ 2f0

    # Freeze a small VAE and standardize each latent channel using training data.
    vae = VAE((8, 8, 1), 2; hidden_dims=(8,))
    fit = AutoencoderExample.train(vae, images, heldout, steps)
    state = Lux.testmode(fit.st)
    latent(x) = first(encode(vae, x, fit.ps, state)).mean
    z = latent(images)
    center = mean(z; dims=(1, 2, 4))
    scale = max.(std(z; dims=(1, 2, 4), corrected=false), 1f-5)
    normalize(v) = (v .- center) ./ scale

    # Conditional velocity prediction and deterministic eight-step DDIM.
    dit = DiT(; image_size=4, patch_size=2, in_channels=2, d_model=16,
              num_heads=2, num_layers=1, time_dim=16, num_classes=2)
    latents = train(rng, dit, schedule, normalize(z), normalize(latent(heldout)), steps;
                    prediction_type=:velocity, conditional=true)
    predict_velocity = diffusion_denoiser(dit, latents.ps, latents.st;
                                          labels=[1, 2, 1, 2], guidance_scale=1.5f0)
    sampled = ddim_sample(schedule, predict_velocity, randn(rng, Float32, 4, 4, 2, 4);
                          prediction_type=:velocity, timesteps=16:-2:2)
    logits, _ = decode(vae, sampled .* scale .+ center, fit.ps, state)
    latent_samples = sigmoid.(logits)
    println("DDPM pixel batch ", size(pixel_samples), ", DDIM decoded batch ", size(latent_samples))
    return (; pixels, latents, pixel_samples, latent_samples)
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && DiffusionExample.main()
