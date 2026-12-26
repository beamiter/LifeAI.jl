module Chapter177DiffusionPipeline

using Test, Lux, Random
using LifeAI: diffusion_timestep_embedding, vit_patchify, vit_unpatchify, UNet, DiT,
    VAE, encode, decode, cosine_diffusion_schedule, ddpm_training_batch, ddpm_loss,
    diffusion_denoiser, ddpm_sample, ddim_sample
import Zygote

@testset "Time conditioning and rectangular patch inversion" begin
    for T in (Float32, Float64)
        x = reshape(T.(1:216), 4, 9, 3, 2)
        features = diffusion_timestep_embedding([1, 20], 5, x)
        @test eltype(features) === T
        @test size(features) == (5, 2)
        @test features[:, 1] ≈ T[cos(1), cos(0.01), sin(1), sin(0.01), 0]
        @test features[:, 2] ≈ T[cos(20), cos(0.2), sin(20), sin(0.2), 0]
        @test diffusion_timestep_embedding(3, 4, x) == diffusion_timestep_embedding([3, 3], 4, x)
        @test diffusion_timestep_embedding(2, 4, x; max_period=4)[2, 1] ≈ cos(T(1))
        patches = vit_patchify(x, (2, 3))
        @test vit_unpatchify(patches, (2, 3), (2, 3)) == x
        @test vit_unpatchify(vit_patchify(x[:, :, :, 1], 1), (4, 9), 1) == x[:, :, :, 1:1]
        grad = only(Zygote.gradient(p -> sum(abs2, vit_unpatchify(p, (2, 3), (2, 3))), patches))
        @test grad == 2 .* patches
    end
    x = zeros(Float32, 4, 4, 1, 2)
    for bad in (false, 0, 1.0, [0, 1], [1.0, 2.0], [true, false], big(typemax(Int)) + 1)
        @test_throws ArgumentError diffusion_timestep_embedding(bad, 4, x)
    end
    @test_throws DimensionMismatch diffusion_timestep_embedding([1], 2, x)
    @test_throws DimensionMismatch diffusion_timestep_embedding(1, 4, x[:, :, :, 1])
    @test_throws ArgumentError diffusion_timestep_embedding(1, 4, Int.(x))
    @test_throws ArgumentError diffusion_timestep_embedding(1, 4, x[:, :, :, 1:0])
    @test_throws ArgumentError diffusion_timestep_embedding(1, 1, x)
    for bad in (1, NaN, Inf, 1e99)
        @test_throws ArgumentError diffusion_timestep_embedding(1, 4, x; max_period=bad)
    end
    @test_throws DimensionMismatch vit_unpatchify(x, 2, 1)
    @test_throws DimensionMismatch vit_unpatchify(zeros(3, 4, 2), 2, 2)
    @test_throws DimensionMismatch vit_unpatchify(zeros(4, 4, 2), (3, 2), 2)
    @test_throws ArgumentError vit_unpatchify(zeros(4, 4, 2), 2, 0)
end

@testset "State threading, weighted objective and classifier-free guidance" begin
    x = ones(Float32, 4, 4, 1, 2)
    st = (; training=Val(true), count=0)
    batch = (; noisy=x, timesteps=[1, 2], target=zero(x))
    model = function (input, p, state)
        shift = length(input) == 3 ? reshape(input[3], 1, 1, 1, :) : 0
        y = p .* first(input) .+ shift
        return y, merge(state, (; count=state.count + 1))
    end
    obj(p) = ddpm_loss(model, batch, p, st; labels=[1, 2], weights=[2, 1])
    loss, next = obj(1f0)
    @test next == (; training=Val(true), count=1)
    @test loss == 8.5f0
    @test only(Zygote.gradient(p -> first(obj(p)), 1f0)) == 7f0
    @test first(ddpm_loss(model, batch, 1f0, st; labels=[1, 2], reduction=:none)) == [4, 9]

    low = (; batch..., noisy=Float16.(x), target=Float16.(zero(x)))
    @test first(ddpm_loss(model, low, 1f0, st)) === 1f0
    for labels in (nothing, [1, 2])
        f = diffusion_denoiser(model, 1f0, st; labels)
        @test eltype(f(low.noisy, 1)) === Float16
    end
    cfg = diffusion_denoiser(model, 1f0, st; labels=[1, 2], guidance_scale=2)
    @test cfg(low.noisy, 1) == low.noisy .+ reshape(Float16[2, 4], 1, 1, 1, 2)
    @test eltype(cfg(low.noisy, 1)) === Float16

    calls = Int[]
    mock = function (input, p, state)
        @test state == (; training=Val(false), count=0)
        push!(calls, length(input))
        return model(input, p, state)
    end
    for (s, expected) in ((0, [2]), (1, [3]), (0.5, [3, 2]), (2, [3, 2]))
        empty!(calls)
        f = diffusion_denoiser(mock, 1f0, st; labels=[1, 2], guidance_scale=s)
        y = f(x, 1)
        @test eltype(y) === Float32
        @test y == x .+ s .* reshape([1, 2], 1, 1, 1, 2)
        @test calls == expected
    end
    @test diffusion_denoiser(mock, 1f0, st)(x, 2) == x
    for bad in (true, -1, NaN, Inf, "1")
        @test_throws ArgumentError diffusion_denoiser(mock, 1f0, st; labels=1, guidance_scale=bad)
    end
    @test_throws ArgumentError diffusion_denoiser(mock, 1f0, st; guidance_scale=2)
    large = diffusion_denoiser(mock, 1f0, st; labels=[1, 2], guidance_scale=1e99)
    @test_throws ArgumentError large(x, 1)
end

@testset "Pixel DDPM and class-conditioned latent DDIM" begin
    rng = Xoshiro(177)
    schedule = cosine_diffusion_schedule(6)
    images = rand(rng, Float32, 8, 8, 1, 2)
    unet = UNet(; base_channels=4, time_dim=8)
    p, s = Lux.setup(rng, unet)
    batch = ddpm_training_batch(rng, schedule, 2f0 .* images .- 1f0)
    y, next = unet((batch.noisy, batch.timesteps), p, s)
    @test ddpm_loss(unet, batch, p, s) == (ddpm_loss(y, batch.noise), next)
    denoise = diffusion_denoiser(unet, p, s)
    sample(seed) = ddpm_sample(Xoshiro(seed), schedule, denoise, batch.noise; clip_sample=true)
    half_batch = ddpm_training_batch(rng, schedule, Float16.(images))
    @test first(ddpm_loss(unet, half_batch, p, s)) isa Float32
    @test eltype(denoise(half_batch.noise, 3)) === Float16
    generated = sample(100)
    @test generated == sample(100)
    @test generated != sample(101)
    @test size(generated) == size(images)
    @test all(v -> -1 <= v <= 1, generated)

    vae = VAE((8, 8, 1), 2; hidden_dims=(8,))
    vp, vs = Lux.setup(rng, vae)
    posterior, state = encode(vae, images, vp, Lux.testmode(vs))
    z = posterior.mean
    dit = DiT(; image_size=4, patch_size=2, in_channels=2, d_model=16, num_heads=2,
              num_layers=1, time_dim=16, num_classes=2)
    dp, ds = Lux.setup(rng, dit)
    batch_z = ddpm_training_batch(rng, schedule, z; prediction_type=:velocity)
    labels = [1, 2]
    loss, _ = ddpm_loss(dit, batch_z, dp, ds; labels)
    @test loss == ddpm_loss(zero(z), batch_z.target)
    # Activate the zero-initialized projections to make labels observable.
    randn!(rng, dp.head.weight)
    randn!(rng, dp.final_modulation.weight)
    guided = diffusion_denoiser(dit, dp, ds; labels, guidance_scale=1.5)
    null = diffusion_denoiser(dit, dp, ds)
    generate(f) = ddim_sample(schedule, f, batch_z.noise; timesteps=[6, 4, 2],
                              prediction_type=:velocity)
    half_sample = ddim_sample(schedule, guided, Float16.(batch_z.noise);
                              timesteps=[6, 3], prediction_type=:velocity)
    @test eltype(half_sample) === Float16
    @test all(isfinite, half_sample)
    sampled = generate(guided)
    @test sampled == generate(guided)
    @test sampled != generate(null)
    @test size(sampled) == size(z)
    decoded, _ = decode(vae, sampled, vp, state)
    @test size(decoded) == size(images)
    @test all(isfinite, decoded)
end

end
