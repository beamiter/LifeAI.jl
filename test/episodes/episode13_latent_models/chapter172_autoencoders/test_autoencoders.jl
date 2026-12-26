module Chapter172Autoencoders

using Test, Lux, Random
using LifeAI: Autoencoder, VariationalAutoencoder, VAE, GaussianSampler,
    reparameterize, gaussian_kl, reconstruction_loss, vae_loss, sample_vae, encode, decode,
    linear_diffusion_schedule, diffuse_sample, diffusion_sample_from_epsilon
import Optimisers, Zygote

@testset "Diagonal Gaussian and reconstruction objectives" begin
    μ = [1.0 0; 0 -2]
    lv = log.([4.0 1; 1 0.25])
    noise = [2.0 1; -1 -2]
    @test reparameterize(μ, lv, noise) ≈ [5.0 1; -1 -3]
    expected = [(1 + 4 - 1 - log(4)) / 2, (4 + 0.25 - 1 - log(0.25)) / 2]
    @test gaussian_kl(μ, lv; reduction=:none) ≈ expected
    @test gaussian_kl(μ, lv; reduction=:sum) ≈ sum(expected)
    @test gaussian_kl(μ, lv) ≈ sum(expected) / 2
    @test gaussian_kl(zeros(2, 3), zeros(2, 3)) == 0
    @test gaussian_kl(zeros(1, 1), fill(1e-9, 1, 1)) ≈ 2.5e-19 rtol=1e-5
    @test gaussian_kl(reshape(μ, 1, 2, 1, 2), reshape(lv, 1, 2, 1, 2)) ≈ sum(expected) / 2

    logits = Float32[-1000 0; 1000 0]
    target = Float32[0 1; 1 0]
    @test reconstruction_loss(logits, target; likelihood=:bernoulli, reduction=:none) ≈
        Float32[0, 2log(2)]
    @test reconstruction_loss(-logits, target; likelihood=:bernoulli, reduction=:sum) ≈
        2000 + 2log(2)
    @test reconstruction_loss(μ, zeros(2, 2); reduction=:none) == [0.5, 2]
    output = (; reconstruction=μ, mean=μ, logvar=lv)
    terms = vae_loss(output, zeros(2, 2); beta=0.2, reduction=:none)
    @test terms.reconstruction == [0.5, 2]
    @test terms.kl ≈ expected
    @test terms.loss ≈ [0.5, 2] + 0.2expected
    @test vae_loss(output, μ; beta=0).loss == 0

    dμ, dlv = Zygote.gradient(gaussian_kl, μ, lv)
    @test dμ ≈ μ ./ 2
    @test dlv ≈ (exp.(lv) .- 1) ./ 4
    dμ, dlv = Zygote.gradient((m, v) -> sum(reparameterize(m, v, noise)), μ, lv)
    @test dμ == ones(2, 2)
    @test dlv ≈ exp.(lv ./ 2) .* noise ./ 2
    grad = only(Zygote.gradient(x -> reconstruction_loss(x, target; likelihood=:bernoulli), logits))
    @test grad ≈ Float32[0 -0.25; 0 0.25]

    @test_throws DimensionMismatch reparameterize(μ, lv, zeros(2, 1))
    @test_throws DimensionMismatch gaussian_kl(μ, zeros(1, 2))
    @test_throws DimensionMismatch reconstruction_loss(target, zeros(2, 1))
    @test_throws DimensionMismatch vae_loss(merge(output, (; reconstruction=zeros(2, 1))), zeros(2, 1))
    @test_throws ArgumentError gaussian_kl(μ, lv; reduction=:bad)
    @test_throws ArgumentError reconstruction_loss(μ, μ; likelihood=:unknown)
    @test_throws ArgumentError reconstruction_loss(μ, μ; likelihood=:bernoulli)
    @test_throws ArgumentError gaussian_kl(zeros(0, 2), zeros(0, 2))
    for beta in (-1, true, NaN, Inf, "0.1")
        @test_throws ArgumentError vae_loss(output, μ; beta)
    end
end

@testset "Gaussian sampler owns a replayable Lux state" begin
    layer = GaussianSampler()
    ps, st = Lux.setup(Xoshiro(1), layer)
    μ = randn(Xoshiro(2), Float32, 2, 4)
    lv = zero(μ)
    first_draw, next = layer((μ, lv), ps, st)
    @test first_draw == first(layer((μ, lv), ps, st))
    @test first_draw != first(layer((μ, lv), ps, next))
    @test first_draw == first(layer((μ, lv), ps, last(Lux.setup(Xoshiro(1), layer))))
    @test layer((μ, lv, zero(μ)), ps, st) == (μ, st)
    inference = Lux.testmode(st)
    @test layer((μ, lv), ps, inference) == (μ, inference)
    @test layer((μ, lv, μ), ps, inference) == (2μ, inference)
    @test first(layer((μ, lv), ps, Lux.trainmode(inference))) == first_draw
    @test_throws ArgumentError layer((μ,), ps, st)
end

@testset "Dense and spatial autoencoders" begin
    rng = Xoshiro(172)
    for (input, shape, latent) in ((6, (6, 3), (2, 3)), ((8, 12, 1), (8, 12, 1, 3), (2, 3, 2, 3)))
        x = rand(rng, Float32, shape)
        ae = Autoencoder(input, 2; hidden_dims=(4, 6))
        ap, state = Lux.setup(rng, ae)
        z, next = encode(ae, x, ap, state)
        @test size(z) == latent
        @test Lux.parameterlength(ae) == Lux.parameterlength(ap)
        y, _ = ae(x, ap, state)
        @test size(y) == shape
        @test y == first(decode(ae, z, ap, next))

        vae = VAE(input, 2; hidden_dims=[4, 6])
        @test vae isa VariationalAutoencoder
        p, s = Lux.setup(rng, vae)
        @test Lux.parameterlength(vae) == Lux.parameterlength(p)
        @test p.mean_head.weight != p.logvar_head.weight
        post, es = encode(vae, x, p, s)
        @test es.sampler === s.sampler
        @test size(post.mean) == size(post.logvar) == latent
        out, ns = vae(x, p, s)
        @test size(out.reconstruction) == shape
        @test out == first(vae(x, p, s))
        @test out.latent != first(vae(x, p, ns)).latent
        @test isfinite(vae_loss(out, x).loss)
        @test vae_loss(out, x).loss isa Float32
        @test length(vae_loss(out, x; reduction=:none).loss) == 3
        deterministic, _ = vae(x, p, Lux.testmode(s))
        @test deterministic.latent == post.mean
        @test deterministic.reconstruction == first(decode(vae, post.mean, p, s))
        fixed, fixed_state = vae(x, p, s; noise=zero(post.mean))
        @test fixed == deterministic
        @test fixed_state.sampler === s.sampler
        prior, drawn = sample_vae(vae, p, Lux.testmode(s); batch_size=3)
        @test size(prior) == shape
        @test prior == first(sample_vae(vae, p, s; batch_size=3))
        @test prior != first(sample_vae(vae, p, drawn; batch_size=3))
        schedule = linear_diffusion_schedule(12)
        noise = randn(rng, Float32, latent)
        noisy = diffuse_sample(schedule, post.mean, noise, 5)
        @test diffusion_sample_from_epsilon(schedule, noisy, noise, 5) ≈ post.mean
        @test_throws DimensionMismatch vae(x, p, s; noise=zeros(Float32, 2, 1))
        @test_throws DimensionMismatch decode(vae, x, p, s)
        @test_throws DimensionMismatch encode(vae, z, p, s)
        @test_throws ArgumentError sample_vae(vae, p, s; batch_size=0)
        @test_throws ArgumentError sample_vae(vae, p, s; batch_size=typemax(Int))
        @test_throws ArgumentError vae(round.(Int, x), p, s)
    end
    @test_throws DimensionMismatch VAE((8, 10, 3), 2)
    @test_throws ArgumentError VAE((8, 8), 2)
    @test_throws ArgumentError VAE(true, 2)
    @test_throws ArgumentError VAE(8, 0)
    @test_throws ArgumentError VAE(8, 2; hidden_dims=())
    @test_throws ArgumentError Autoencoder(8, 2; hidden_dims=(4, 0))
    @test_throws ArgumentError Autoencoder(typemax(Int), 3)
end

@testset "VAE gradients reach both posterior heads" begin
    rng = Xoshiro(172)
    for (input, shape) in ((6, (6, 3)), ((8, 8, 1), (8, 8, 1, 3)))
        x = rand(rng, Float32, shape)
        m = VAE(input, 2; hidden_dims=(4,))
        p, s = Lux.setup(rng, m)
        loss(params) = vae_loss(first(m(x, params, s)), x; beta=0.1f0).loss
        g = only(Zygote.gradient(loss, p))
        for grad in (g.mean_head.weight, g.logvar_head.weight,
                     first(g.encoder).weight, last(g.decoder).weight)
            @test all(isfinite, grad)
            @test any(!iszero, grad)
        end
        opt = Optimisers.setup(Optimisers.Descent(1f-4), p)
        _, trained = Optimisers.update(opt, p, g)
        @test loss(trained) < loss(p)
    end
end

end
