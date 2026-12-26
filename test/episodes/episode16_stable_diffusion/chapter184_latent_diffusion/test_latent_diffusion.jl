module Chapter184LatentDiffusion

using Test, Lux, Random, Statistics
using NNlib: sigmoid
using LifeAI: ByteTokenizer, vocab_size, CLIP, VAE, TextUNet, StableDiffusion,
    TextToImagePipeline, cosine_diffusion_schedule, encode, decode, reparameterize,
    clip_text_condition, latent_diffusion_cache, latent_diffusion_stats,
    latent_diffusion_batch, ddpm_training_batch, ddpm_loss, ddim_sample, text_to_image
import Zygote

function fixture()
    rng = Xoshiro(184)
    tok = ByteTokenizer()
    clip = CLIP(; vocab_size=vocab_size(tok), max_length=10, image_size=8,
                patch_size=4, d_model=8, num_heads=2, num_layers=1, embed_dim=6)
    vae = VAE((8, 8, 3), 2; hidden_dims=(8,))
    model = TextUNet(; context_dim=8, image_size=4, in_channels=2, base_channels=4,
                     time_dim=8, num_heads=2)
    schedule = cosine_diffusion_schedule(4)
    pipeline(; kwargs...) = StableDiffusion(tok, clip, vae, model, schedule; kwargs...)
    cp, cs = Lux.setup(rng, clip)
    vp, vs = Lux.setup(rng, vae)
    dp, ds = Lux.setup(rng, model)
    ps = (; clip=cp, vae=vp, denoiser=dp)
    st = (; clip=cs, vae=vs, denoiser=ds)
    images = rand(rng, Float32, 8, 8, 3, 3)
    captions = ["红", "blue", "y"]
    return pipeline, ps, st, images, captions
end

@testset "Channel statistics and unequal calibration batches" begin
    raw = reshape(Float64.(1:48), 2, 4, 2, 3)
    raw[:, :, 1, :] .+= 1e9
    dims = (1, 2, 4)
    # Splitting across a short final batch must not give it equal weight.
    visits = Int[]
    parts = (begin
        push!(visits, length(indices))
        raw[:, :, :, indices]
    end for indices in (1:2, 3:3))
    stats = latent_diffusion_stats(parts)
    @test visits == [2, 1]
    @test stats.latent_mean == mean(raw; dims)
    @test stats.latent_std ≈ std(raw; dims, corrected=false)
    @test stats.latent_std ≈ latent_diffusion_stats(raw).latent_std
    flat = latent_diffusion_stats(ones(Float16, 2, 2, 1, 1); min_std=0.25)
    @test only(flat.latent_std) === 0.25f0
    @test_throws ArgumentError latent_diffusion_stats(Any[])
    @test_throws ArgumentError latent_diffusion_stats(raw; sample_posterior=true)
    @test_throws ArgumentError latent_diffusion_stats(raw; min_std=0)
    @test_throws ArgumentError latent_diffusion_stats(raw; min_std=Inf)
    @test_throws ArgumentError latent_diffusion_stats(fill(NaN32, 1, 1, 1, 1))
    @test_throws DimensionMismatch latent_diffusion_stats(ones(2, 2))
    @test_throws DimensionMismatch latent_diffusion_stats((raw, ones(2, 4, 1, 1)))
end

@testset "Frozen encoders, cache and training noise" begin
    make, ps, st, images, captions = fixture()
    pipe = make()
    cache = latent_diffusion_cache(pipe, images, captions, ps, st)
    @test length(cache) == length(captions)
    posterior = first(encode(pipe.vae, images, ps.vae, Lux.testmode(st.vae)))
    @test cache.mean == posterior.mean
    @test cache.logvar == posterior.logvar
    @test size(cache.tokens) == (8, 6, 4)
    @test sum(cache.mask[:, end]) == 2
    @test isnothing(only(Zygote.gradient(images) do x
        sum(latent_diffusion_cache(pipe, x, captions, ps, st).mean)
    end))

    dims = (1, 2, 4)
    stats = latent_diffusion_stats(cache)
    sampled = latent_diffusion_stats(cache; sample_posterior=true)
    @test stats.latent_mean ≈ mean(posterior.mean; dims)
    @test stats.latent_std ≈ std(posterior.mean; dims, corrected=false)
    @test sampled.latent_mean == stats.latent_mean
    @test sampled.latent_std .^ 2 ≈ stats.latent_std .^ 2 .+ mean(exp.(posterior.logvar); dims)

    for kind in (:epsilon, :sample, :velocity)
        sd = make(; stats..., prediction_type=kind)
        b = latent_diffusion_batch(Xoshiro(12), sd, cache)
        direct = latent_diffusion_batch(Xoshiro(12), sd, images, captions, ps, st)
        @test b == direct
        @test all(!, b.dropped)
        @test b.clean ≈ (posterior.mean .- stats.latent_mean) ./ stats.latent_std
        oracle = ddpm_training_batch(Xoshiro(12), sd.schedule, b.clean; prediction_type=kind)
        @test b.timesteps == oracle.timesteps
        @test b.noisy == oracle.noisy
        @test b.target == oracle.target
        @test b.noise == oracle.noise
        @test b.condition.tokens == cache.tokens[:, :, 1:3]
        @test b.condition.mask == cache.mask[:, 1:3]
    end

    sd = make(; sampled..., prediction_type=:velocity)
    ids = [3, 1, 3, 2]
    rng, ref = Xoshiro(73), Xoshiro(73)
    b = latent_diffusion_batch(rng, sd, cache; indices=ids, sample_posterior=true,
                               conditioning_dropout=0.5)
    znoise = randn(ref, Float32, 4, 4, 2, 4)
    z = reparameterize(cache.mean[:, :, :, ids], cache.logvar[:, :, :, ids], znoise)
    @test b.clean ≈ (z .- sampled.latent_mean) ./ sampled.latent_std
    @test b.clean[:, :, :, 1] != b.clean[:, :, :, 3]
    oracle = ddpm_training_batch(ref, sd.schedule, b.clean; prediction_type=:velocity)
    @test b.target == oracle.target
    @test b.dropped == (rand(ref, length(ids)) .< 0.5)
    @test rand(ref) == rand(rng)
    cols = ifelse.(b.dropped, 4, ids)
    @test b.condition.tokens == cache.tokens[:, :, cols]
    @test b.condition.mask == cache.mask[:, cols]
    loss, _ = ddpm_loss(sd.denoiser, b, ps.denoiser, st.denoiser; condition=b.condition)
    @test isfinite(loss)

    r1, r2 = Xoshiro(11), Xoshiro(11)
    plain = latent_diffusion_batch(r1, pipe, cache)
    empty = latent_diffusion_batch(r2, pipe, cache; conditioning_dropout=1)
    @test empty.noisy == plain.noisy
    @test all(empty.dropped)
    @test rand(r1) == rand(r2)
    @test all(sum(empty.condition.mask; dims=1) .== 2)
    @test empty.condition.tokens == cache.tokens[:, :, [4, 4, 4]]
end

@testset "Reverse diffusion in standardized latent space" begin
    make, ps, st, images, captions = fixture()
    μ = reshape(Float32[0.2, -0.15], 1, 1, 2, 1)
    σ = reshape(Float32[1.5, 2.25], 1, 1, 2, 1)
    pipe = make(; latent_mean=vec(μ), latent_std=σ, prediction_type=:velocity)
    noise = randn(Xoshiro(12), Float32, 4, 4, 2, 3)
    conditioned(texts) = first(clip_text_condition(pipe.clip, pipe.tokenizer, texts,
                                                  ps.clip, Lux.testmode(st.clip)))
    pos, neg = conditioned(captions), conditioned(["", "", ""])
    function predict(x, t)
        model(c) = first(pipe.denoiser((x, t, c), ps.denoiser, Lux.testmode(st.denoiser)))
        a, b = model(pos), model(neg)
        return b .+ 1.5f0 .* (a .- b)
    end
    latent = ddim_sample(pipe.schedule, predict, noise; timesteps=[4, 2], prediction_type=:velocity)
    expected = sigmoid.(first(decode(pipe.vae, latent .* σ .+ μ, ps.vae, Lux.testmode(st.vae))))
    rng = Xoshiro(185)
    actual = text_to_image(rng, pipe, captions, ps, st; timesteps=[4, 2],
                           initial_noise=noise, guidance_scale=1.5)
    @test actual ≈ expected
    @test rand(rng) == rand(Xoshiro(185))
    @test size(actual) == size(images)
    @test all(v -> 0 <= v <= 1, actual)
    alias = TextToImagePipeline(pipe.tokenizer, pipe.clip, pipe.denoiser, pipe.schedule;
                                vae=pipe.vae, latent_mean=μ, latent_std=σ, prediction_type=:velocity)
    @test text_to_image(rng, alias, captions, ps, st; timesteps=[4, 2],
                        initial_noise=noise, guidance_scale=1.5) == actual
    full(seed) = text_to_image(Xoshiro(seed), pipe, "red", ps, st; sampler=:ddpm,
                              guidance_scale=1.2, negative_prompts="blue")
    @test full(11) == full(11)
    @test full(11) != full(12)
    cache = latent_diffusion_cache(pipe, images, captions, ps, st)
    scaled = make(; latent_std=inv(0.18215f0))
    @test latent_diffusion_batch(rng, scaled, cache).clean ≈ 0.18215f0 .* cache.mean
end

@testset "Invalid input fails before sampling" begin
    make, ps, st, images, captions = fixture()
    pipe = make()
    cache = latent_diffusion_cache(pipe, images, captions, ps, st)
    @test_throws DimensionMismatch make(; latent_std=ones(3))
    @test_throws ArgumentError make(; latent_std=0)
    @test_throws ArgumentError make(; prediction_type=:invalid)
    @test_throws DimensionMismatch StableDiffusion(
        pipe.tokenizer, pipe.clip, VAE((8, 8, 3), 3; hidden_dims=(8,)), pipe.denoiser, pipe.schedule)
    @test_throws ArgumentError latent_diffusion_cache(pipe, images .+ 1f0, captions, ps, st)
    @test_throws DimensionMismatch latent_diffusion_cache(pipe, images, ["one"], ps, st)
    @test_throws ArgumentError latent_diffusion_cache(
        pipe, images, ["too many tokens", "", ""], ps, st)
    rng = Xoshiro(184)
    for bad in (false, 1.1, -0.1, NaN)
        @test_throws ArgumentError latent_diffusion_batch(rng, pipe, cache; conditioning_dropout=bad)
    end
    @test_throws ArgumentError latent_diffusion_batch(rng, pipe, cache; indices=Int[])
    @test_throws ArgumentError latent_diffusion_batch(rng, pipe, cache; indices=[true])
    @test_throws BoundsError latent_diffusion_batch(rng, pipe, cache; indices=[0])
    @test_throws BoundsError latent_diffusion_batch(rng, pipe, cache; indices=[4])
    @test rand(rng) == rand(Xoshiro(184))
end

end
