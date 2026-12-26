module Chapter185Training

using Test, Lux, Random, JSON3, FileIO, ImageIO, Serialization
using ColorTypes: RGB
using LifeAI: ImageCaptionDataset, image_caption_batch, ByteTokenizer, vocab_size,
    CLIP, TextUNet, VAE, StableDiffusion, train_stable_diffusion, cosine_diffusion_schedule,
    text_to_image, latent_diffusion_cache, latent_diffusion_stats

include(joinpath(@__DIR__, "..", "..", "..", "..", "examples", "stable_diffusion.jl"))
const Demo = StableDiffusionExample

function dataset(dir)
    path = joinpath(dir, "captions.jsonl")
    rng = Xoshiro(185)
    open(path, "w") do io
        for (i, caption) in enumerate(["蓝", "red", "green"])
            image = "image$i.png"
            x = rand(rng, Float32, 10, 8, 3) .* 0.15f0
            x[:, :, i] .+= 0.75f0
            save(joinpath(dir, image), RGB.(x[:, :, 1], x[:, :, 2], x[:, :, 3]))
            println(io, JSON3.write((; image, caption)))
        end
    end
    return ImageCaptionDataset(path; image_size=8)
end

function pipeline(; max_length=12)
    tok = ByteTokenizer()
    clip = CLIP(; vocab_size=vocab_size(tok), max_length, image_size=8, patch_size=4,
                d_model=8, num_heads=2, num_layers=1, embed_dim=6)
    vae = VAE((8, 8, 3), 2; hidden_dims=(4,))
    model = TextUNet(; context_dim=8, image_size=4, in_channels=2, base_channels=4,
                     channel_mults=(1, 2), time_dim=8, num_heads=2)
    return StableDiffusion(tok, clip, vae, model, cosine_diffusion_schedule(6);
                           prediction_type=:velocity)
end

@testset "Training on a local manifest" begin
    mktempdir() do dir
        data = dataset(dir)
        original = pipeline()
        events = NamedTuple[]
        options = (; batch_size=2, vae_steps=2, clip_steps=2, diffusion_steps=3,
                    conditioning_dropout=0.25f0, sample_posterior=true)
        # Exercise a singleton tail, a new permutation, and streaming calibration.
        fit = train_stable_diffusion(Xoshiro(185), original, data; options..., progress=e->push!(events,e))
        @test map(e->e.phase, events) == [:vae, :vae, :clip, :clip, :diffusion, :diffusion, :diffusion]
        @test map(e->e.epoch, events) == [1, 1, 1, 2, 1, 1, 2]
        @test map(e->e.step, events) == [1, 2, 1, 2, 1, 2, 3]
        @test all(e -> isfinite(e.loss) && e.loss >= 0, events)
        @test fit.losses.diffusion == [e.loss for e in events if e.phase == :diffusion]
        @test original.latent_mean == 0 && original.latent_std == 1
        @test size(fit.pipe.latent_mean) == size(fit.pipe.latent_std) == (1, 1, 2, 1)

        all_rows = image_caption_batch(data)
        cache = latent_diffusion_cache(original, all_rows.images, all_rows.captions, fit.ps, fit.st)
        stats = latent_diffusion_stats(cache; sample_posterior=true)
        @test fit.pipe.latent_mean ≈ stats.latent_mean
        @test fit.pipe.latent_std ≈ stats.latent_std
        # Check all three parameter groups moved relative to the seeded initialization.
        init = Xoshiro(185)
        for key in (:vae, :clip, :denoiser)
            initial, _ = Lux.setup(init, getproperty(original, key))
            @test initial != getproperty(fit.ps, key)
        end
        replay = train_stable_diffusion(Xoshiro(185), original, data; options...)
        @test replay.losses == fit.losses
        @test replay.ps == fit.ps

        # With supplied parameters the default is denoiser-only fine-tuning.
        continued = train_stable_diffusion(Xoshiro(186), fit.pipe, data; fit.ps, fit.st,
            batch_size=3, diffusion_steps=1, sample_posterior=true)
        @test continued.pipe === fit.pipe
        @test isempty(continued.losses.vae) && isempty(continued.losses.clip)
        @test continued.ps.clip == fit.ps.clip && continued.ps.vae == fit.ps.vae
        @test continued.st.clip == fit.st.clip && continued.st.vae == fit.st.vae
        @test continued.ps.denoiser != fit.ps.denoiser

        # Updating a previously frozen VAE must reactivate posterior sampling and
        # calibrate the new encoder using the whole dataset, even at batch size 1.
        updated = train_stable_diffusion(Xoshiro(187), fit.pipe, data; fit.ps,
            st=Lux.testmode(fit.st), batch_size=1, vae_steps=1, diffusion_steps=1)
        @test updated.st.vae.sampler.training === Val(true)
        @test updated.ps.vae != fit.ps.vae
        @test updated.ps.clip == fit.ps.clip
        new_cache = latent_diffusion_cache(original, all_rows.images, all_rows.captions,
                                            updated.ps, updated.st)
        new_stats = latent_diffusion_stats(new_cache)
        @test updated.pipe.latent_mean ≈ new_stats.latent_mean
        @test updated.pipe.latent_std ≈ new_stats.latent_std

        checkpoint = joinpath(dir, "test.jls")
        serialize(checkpoint, (; unrelated=true))
        @test_throws ArgumentError Demo.load_model(checkpoint)
        @test_throws ArgumentError Demo.save_model(dir, continued)
        @test Demo.save_model(checkpoint, continued) == checkpoint
        restored = Demo.load_model(checkpoint)
        @test !haskey(restored, :losses)
        function sample(model)
            return text_to_image(Xoshiro(187), model.pipe, ["蓝", "red"], model.ps, model.st;
                                 guidance_scale=1.5f0, timesteps=[6, 3])
        end
        y = sample(restored)
        @test y == sample(continued)
        @test size(y) == (8, 8, 3, 2)
        @test all(v -> 0 <= v <= 1, y)
        out = joinpath(dir, "pair.png")
        @test Demo.run_cli(["generate", checkpoint, out, "蓝", "red"]) == out
        @test size(load(out)) == (40, 80)
        @test_throws ArgumentError Demo.run_cli(["generate", checkpoint, out])
        @test_throws ArgumentError Demo.run_cli(["train", "captions.jsonl", out])
    end
end

@testset "Validate before drawing batches" begin
    mktempdir() do dir
        data = dataset(dir)
        pipe = pipeline()
        rng = Xoshiro(188)
        for bad in ((; batch_size=1), (; batch_size=0), (; vae_steps=-1), (; clip_steps=true),
                    (; diffusion_steps=0), (; learning_rate=Inf), (; clip_lr=0),
                    (; vae_lr=-1), (; beta=-1), (; conditioning_dropout=2), (; ps=(;)))
            @test_throws ArgumentError train_stable_diffusion(rng, pipe, data; bad...)
        end
        @test_throws ArgumentError train_stable_diffusion(rng, pipeline(; max_length=4), data)
        wrong = ImageCaptionDataset(joinpath(dir, "captions.jsonl"); image_size=12)
        @test_throws DimensionMismatch train_stable_diffusion(rng, pipe, wrong)
        @test rand(rng) == rand(Xoshiro(188))
    end
end

end
