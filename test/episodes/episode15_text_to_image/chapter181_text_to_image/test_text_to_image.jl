module Chapter181TextToImage

using Test, Lux, Random
using LifeAI: ByteTokenizer, fit_byte_bpe, encode, decode, special_token_id, vocab_size,
    CLIP, TextDiT, VAE, TextToImagePipeline, clip_tokenize, clip_text_condition,
    clip_encode_text, ddpm_training_batch, ddpm_loss, cosine_diffusion_schedule,
    diffusion_denoiser, ddim_sample, text_to_image
using NNlib: sigmoid
import Zygote

@testset "Prompt boundaries and right padding" begin
    for tok in (ByteTokenizer(), fit_byte_bpe(["蓝", "纹"]; min_frequency=1))
        strings = ["蓝纹", "a", ""]
        batch = clip_tokenize(tok, strings; max_length=12)
        @test size(batch.ids) == size(batch.mask) == (length(encode(tok, "蓝纹")) + 2, 3)
        @test eltype(batch.mask) === Bool
        for (i, text) in enumerate(strings)
            ids = encode(tok, text; add_special_tokens=true)
            n = length(ids)
            @test batch.ids[1:n, i] == ids
            @test batch.mask[:, i] == (axes(batch.ids, 1) .<= n)
            @test all(==(special_token_id(tok, :pad)), batch.ids[n+1:end, i])
        end
        @test size(clip_tokenize(tok, ""; max_length=2).ids) == (2, 1)
        @test_throws ArgumentError clip_tokenize(tok, "long"; max_length=3)
        trimmed = clip_tokenize(tok, "long"; max_length=4, truncate=true)
        @test vec(trimmed.ids) == encode(tok, "lo"; add_special_tokens=true)
        @test all(trimmed.mask)
        @test_throws ArgumentError clip_tokenize(tok, ""; max_length=1)
        @test_throws ArgumentError clip_tokenize(tok, String[]; max_length=8)
    end
    @test_throws ArgumentError clip_tokenize(ByteTokenizer(; special_tokens=()), ""; max_length=8)
end

function fixture()
    rng = Xoshiro(181)
    tok = ByteTokenizer()
    clip = CLIP(; vocab_size=vocab_size(tok), max_length=10, image_size=8, in_channels=1,
                patch_size=4, d_model=8, num_heads=2, num_layers=1, embed_dim=6)
    model = TextDiT(; context_dim=8, image_size=4, patch_size=2, in_channels=2,
                    d_model=12, num_heads=2, num_layers=1, time_dim=8)
    schedule = cosine_diffusion_schedule(6)
    cp, cs = Lux.setup(rng, clip)
    dp, ds = Lux.setup(rng, model)
    return (TextToImagePipeline(tok, clip, model, schedule; prediction_type=:velocity),
            (; clip=cp, denoiser=dp), (; clip=cs, denoiser=ds))
end

@testset "Gradients from diffusion into the CLIP text encoder" begin
    pipe, ps, st = fixture()
    prompts = ["蓝", "red!"]
    rng = Xoshiro(182)
    x = randn(rng, Float32, 4, 4, 2, 2)
    batch = ddpm_training_batch(rng, pipe.schedule, x; prediction_type=:velocity)
    text = clip_tokenize(pipe.tokenizer, prompts; max_length=pipe.clip.max_length)
    features, state = clip_encode_text(pipe.clip, text.ids, text.mask, ps.clip, st.clip)
    cond, next = clip_text_condition(pipe.clip, pipe.tokenizer, prompts, ps.clip, st.clip)
    @test next == state
    @test cond == (; tokens=features.tokens, mask=text.mask)
    @test size(cond.tokens) == (8, 6, 2)
    function objective(p)
        condition, _ = clip_text_condition(pipe.clip, pipe.tokenizer, prompts, p.clip, st.clip)
        return first(ddpm_loss(pipe.denoiser, batch, p.denoiser, st.denoiser; condition))
    end
    loss, grads = Zygote.withgradient(objective, ps)
    @test isfinite(loss)
    grad = only(grads)
    for tensor in (grad.clip.token_embedding.weight, grad.clip.position_embedding.weight,
                   grad.denoiser.blocks.layer_1.cross_attn.k_proj.weight, grad.denoiser.head.weight)
        @test all(isfinite, tensor)
        @test any(!iszero, tensor)
    end
    @test all(iszero, grad.clip.token_embedding.weight[:, special_token_id(pipe.tokenizer, :pad)])
    @test_throws ArgumentError ddpm_loss(pipe.denoiser, batch, ps.denoiser, st.denoiser;
                                         labels=[1, 2], condition=cond)
end

@testset "CFG, negative prompts and reproducible samplers" begin
    pipe, ps, st = fixture()
    texts = ["红", "blue"]
    rng = Xoshiro(183)
    noise = repeat(randn(rng, Float32, 4, 4, 2, 1), 1, 1, 1, 2)
    original = copy(noise)
    function sample(prompts=texts; kwargs...)
        return text_to_image(rng, pipe, prompts, ps, st; initial_noise=noise,
                             timesteps=[6, 4, 2], kwargs...)
    end
    reference = copy(rng)
    plain = sample()
    @test plain == sample()
    @test rand(rng) == rand(reference)
    @test plain[:, :, :, 1] != plain[:, :, :, 2]
    @test sample(reverse(texts)) ≈ reverse(plain; dims=4)
    @test sample(; guidance_scale=0) ≈ sample(["", ""])
    @test sample(; guidance_scale=0, negative_prompts="blue") ≈ sample(["blue", "blue"])
    negative = ["", "绿"]
    guided = sample(; guidance_scale=1.5, negative_prompts=negative)
    @test size(guided) == size(noise)
    @test all(v -> 0 <= v <= 1, guided)
    @test guided != plain
    @test noise == original
    context(p) = first(clip_text_condition(pipe.clip, pipe.tokenizer, p, ps.clip, Lux.testmode(st.clip)))
    positive, baseline = context(texts), context(negative)
    function manual(x, t)
        predict(cond) = first(pipe.denoiser((x, t, cond), ps.denoiser, Lux.testmode(st.denoiser)))
        a, b = predict(positive), predict(baseline)
        return b .+ 1.5f0 .* (a .- b)
    end
    expected = ddim_sample(pipe.schedule, manual, noise; timesteps=[6, 4, 2],
                           prediction_type=:velocity, clip_sample=true)
    @test guided ≈ (expected .+ 1f0) ./ 2f0
    @test_throws ArgumentError diffusion_denoiser(pipe.denoiser, ps.denoiser, st.denoiser;
                                                  condition=positive, guidance_scale=2)
    @test_throws ArgumentError diffusion_denoiser(pipe.denoiser, ps.denoiser, st.denoiser;
                                                  negative_condition=baseline)
    @test_throws ArgumentError diffusion_denoiser(pipe.denoiser, ps.denoiser, st.denoiser;
                                                  labels=1, condition=positive)
    full(seed) = text_to_image(Xoshiro(seed), pipe, "蓝", ps, st; sampler=:ddpm)
    @test size(full(7)) == (4, 4, 2, 1)
    @test full(7) == full(7)
    @test full(7) != full(8)
    # The two finite predictions differ by more than floatmax(Float16).
    extreme(input, p, s) = (fill(Float16(input[3]), size(input[1])), s)
    halfway = diffusion_denoiser(extreme, (;), (;); condition=40000, negative_condition=-40000,
                                 guidance_scale=0.5)
    @test all(iszero, halfway(Float16.(noise), 1))
    untouched = copy(rng)
    @test_throws ArgumentError text_to_image(rng, pipe, texts, ps, st; timesteps=[6, 6])
    @test_throws BoundsError text_to_image(rng, pipe, texts, ps, st; timesteps=[0])
    @test_throws ArgumentError text_to_image(rng, pipe, texts, ps, st;
                                            initial_noise=fill(NaN32, size(noise)))
    @test rand(rng) == rand(untouched)
    @test_throws ArgumentError sample(; sampler=:unknown)
    @test_throws ArgumentError sample(; sampler=:ddpm)
    @test_throws ArgumentError sample(; guidance_scale=Inf)
    @test_throws ArgumentError sample(; negative_prompts="unused")
    @test_throws DimensionMismatch sample(; guidance_scale=2, negative_prompts=["single"])
    @test_throws DimensionMismatch sample("one")
    @test_throws ArgumentError sample(["long prompt", ""])
end

@testset "Standardized latent diffusion and VAE decoding" begin
    base, ps, st = fixture()
    rng = Xoshiro(184)
    vae = VAE((8, 8, 1), 2; hidden_dims=(8,))
    vp, vs = Lux.setup(rng, vae)
    pipe(; kwargs...) = TextToImagePipeline(base.tokenizer, base.clip, base.denoiser,
                                             base.schedule; kwargs...)
    center = reshape(Float32[0.2, -0.1], 1, 1, 2, 1)
    scale = Float32[1.5, 0.5]
    prompts = ["red", ""]
    noise = randn(rng, Float32, 4, 4, 2, 2)
    for (mu, sigma) in ((center, scale), (0, 1))
        pipeline = pipe(; vae, latent_mean=mu, latent_std=sigma, prediction_type=:sample)
        generated = text_to_image(rng, pipeline, prompts, (; ps..., vae=vp), (; st..., vae=vs);
                                  initial_noise=noise, timesteps=[6])
        condition, _ = clip_text_condition(base.clip, base.tokenizer, prompts, ps.clip, Lux.testmode(st.clip))
        latent, _ = base.denoiser((noise, 6, condition), ps.denoiser, Lux.testmode(st.denoiser))
        z = sigma isa Number ? latent : latent .* reshape(scale, 1, 1, 2, 1) .+ center
        logits, _ = decode(vae, z, vp, Lux.testmode(vs))
        @test generated ≈ sigmoid.(logits)
        @test size(generated) == (8, 8, 1, 2)
        @test all(v -> 0 <= v <= 1, generated)
    end
    @test_throws DimensionMismatch pipe(; vae=VAE((8, 8, 1), 3; hidden_dims=(8,)))
    @test_throws ArgumentError pipe(; latent_mean=0.25)
    @test_throws ArgumentError pipe(; vae, latent_std=0)
    @test_throws ArgumentError pipe(; vae, latent_mean=Inf)
    @test_throws ArgumentError pipe(; vae, latent_std=[-1, 1])
    @test_throws DimensionMismatch pipe(; vae, latent_std=[1])
    @test_throws ArgumentError pipe(; prediction_type=:invalid)
    @test_throws DimensionMismatch TextToImagePipeline(
        fit_byte_bpe(["蓝"]; min_frequency=1), base.clip, base.denoiser, base.schedule)
    @test_throws DimensionMismatch TextToImagePipeline(
        base.tokenizer, base.clip, TextDiT(; context_dim=9), base.schedule)
end

end
