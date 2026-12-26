# Run on CPU with julia --project=. examples/autoencoders.jl
module AutoencoderExample

using LifeAI: Autoencoder, VAE, VQVAE, encode, decode, reconstruction_loss,
    vae_loss, vqvae_loss, sample_vae, linear_diffusion_schedule,
    diffuse_sample, diffusion_sample_from_epsilon
using Lux
using NNlib: sigmoid
using Random: Xoshiro, randn
using Statistics: mean
import Optimisers
import Zygote

function bars(rng, n)
    x = 0.04f0 .* rand(rng, Float32, 8, 8, 1, n)
    for i in 1:n
        p = rand(rng, 1:7)
        intensity = 0.8f0 + 0.15f0 * rand(rng, Float32)
        if isodd(i)
            x[p:p+1, :, 1, i] .+= intensity
        else
            x[:, p:p+1, 1, i] .+= intensity
        end
    end
    return x
end

objective(::Autoencoder, y, x) = reconstruction_loss(y, x; likelihood=:bernoulli)
objective(::VAE, y, x) = vae_loss(y, x; likelihood=:bernoulli, beta=0.1f0).loss
objective(::VQVAE, y, x) = vqvae_loss(y, x; likelihood=:bernoulli).loss

function evaluate(model, images, ps, st)
    y, _ = model(images, ps, Lux.testmode(st))
    logits = model isa Autoencoder ? y : y.reconstruction
    return mean(abs2, sigmoid.(logits) .- images)
end

function train(model, train_images, test_images, steps)
    ps, st = Lux.setup(Xoshiro(172), model)
    opt = Optimisers.setup(Optimisers.Adam(0.01f0), ps)
    before = evaluate(model, test_images, ps, st)
    for _ in 1:steps
        (_, st), gradients = Zygote.withgradient(ps) do params
            y, next = model(train_images, params, st)
            return objective(model, y, train_images), next
        end
        opt, ps = Optimisers.update(opt, ps, only(gradients))
    end
    after = evaluate(model, test_images, ps, st)
    println(nameof(typeof(model)), " held-out pixel MSE ", before, " -> ", after)
    return (; before, after, ps, st)
end

function main(; steps=60)
    rng = Xoshiro(172)
    train_images, test_images = bars(rng, 32), bars(rng, 16)
    input = (8, 8, 1)
    models = (Autoencoder(input, 2; hidden_dims=(8,)),
              VAE(input, 2; hidden_dims=(8,)),
              VQVAE(input, 2, 16; hidden_dims=(8,)))
    results = map(m -> train(m, train_images, test_images, steps), models)

    # The VAE posterior mean is also a spatial input to diffusion.
    vae, fit = models[2], results[2]
    posterior, state = encode(vae, test_images, fit.ps, Lux.testmode(fit.st))
    z = posterior.mean
    schedule = linear_diffusion_schedule(32)
    noise = randn(rng, Float32, size(z))
    noisy = diffuse_sample(schedule, z, noise, 12)
    restored = diffusion_sample_from_epsilon(schedule, noisy, noise, 12)
    @assert restored ≈ z
    generated, _ = sample_vae(vae, fit.ps, state; batch_size=4)
    println("VAE latent shape ", size(z), ", prior sample shape ", size(generated))

    # Only the integer grid and trained parameters are needed for decoding.
    vq, fit = models[3], results[3]
    ids, state = encode(vq, test_images, fit.ps, Lux.testmode(fit.st))
    logits, _ = decode(vq, ids, fit.ps, state)
    @assert size(logits) == size(test_images)
    println("Code grid ", size(ids), ", distinct codes in use ", length(unique(ids)))
    return results
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && AutoencoderExample.main()
