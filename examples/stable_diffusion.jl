# julia --project=. examples/stable_diffusion.jl demo
# Train only on image-caption pairs you have permission to use.
module StableDiffusionExample

using LifeAI: CLIP, VAE, TextUNet, StableDiffusion, ImageCaptionDataset, image_caption_batch,
    train_stable_diffusion, text_to_image, fit_byte_bpe, vocab_size, cosine_diffusion_schedule,
    clip_tokenize, encode, decode
using Lux, Random
using Statistics: mean
using Serialization: serialize, deserialize
using NNlib: sigmoid
using ColorTypes: RGB
using FileIO, ImageIO
include("data/prepare_photo_captions.jl")

const FORMAT = "LifeAI.photo_diffusion.v1"
const OUT = joinpath("artifacts", "stable_diffusion")

function build_pipeline(data; prediction_type=:sample)
    # Learn byte merges inside characters, never a token for a complete caption.
    characters = Set{Char}()
    for caption in data.captions
        union!(characters, caption)
    end
    tokenizer = fit_byte_bpe(string.(sort!(collect(characters))); min_frequency=1)
    clip = CLIP(; vocab_size=vocab_size(tokenizer), max_length=64, image_size=data.image_size,
                patch_size=8, in_channels=3, d_model=16, num_heads=2, num_layers=1,
                embed_dim=16, mlp_ratio=2)
    vae = VAE((data.image_size..., 3), 4; hidden_dims=(16, 32))
    denoiser = TextUNet(; image_size=vae.latent_shape[1:2], in_channels=vae.latent_shape[3],
                         context_dim=clip.d_model, base_channels=16, channel_mults=(1, 2),
                         time_dim=32, num_heads=2)
    return StableDiffusion(tokenizer, clip, vae, denoiser, cosine_diffusion_schedule(16);
                           prediction_type)
end

function progress(info)
    if info.step == 1 || info.step == info.steps || info.step % 40 == 0
        println(info.phase, " ", info.step, "/", info.steps, " loss ", info.loss)
        flush(stdout)
    end
end

function train(manifest; seed=185, image_size=32, prediction_type=:sample, vae_steps=140,
               clip_steps=50, diffusion_steps=240, batch_size=4, kwargs...)
    data = ImageCaptionDataset(manifest; image_size)
    pipe = build_pipeline(data; prediction_type)
    return train_stable_diffusion(Xoshiro(seed), pipe, data; batch_size, vae_steps, clip_steps,
                                  diffusion_steps, progress, kwargs...)
end

# Inference needs only the calibrated pipeline, parameters and test state.
function save_model(path, fit)
    isdir(path) && throw(ArgumentError("checkpoint path is a directory"))
    dir = dirname(abspath(path))
    mkpath(dir)
    mktempdir(dir) do tmp
        file = joinpath(tmp, "weights.jls")
        serialize(file, (; format=FORMAT, fit.pipe, fit.ps, fit.st))
        mv(file, path; force=true)
    end
    return path
end

# Only deserialize trusted local artifacts under the same Julia and project versions.
function load_model(path)
    fit = deserialize(path)
    fit isa NamedTuple && haskey(fit, :format) && fit.format == FORMAT &&
        haskey(fit, :pipe) && fit.pipe isa StableDiffusion && haskey(fit, :ps) && haskey(fit, :st) ||
        throw(ArgumentError("expected a LifeAI photo diffusion model"))
    return fit
end

function generate(fit, prompts; seed=186, guidance_scale=1.25f0, negative_prompts=nothing,
                  sampler=:ddim,
                  timesteps=sampler === :ddim ? (length(fit.pipe.schedule.betas):-2:1) : nothing)
    rng = Xoshiro(seed)
    count = prompts isa AbstractString ? 1 : length(prompts)
    # Hold initial noise fixed across the prompt batch for comparison.
    noise = randn(rng, Float32, fit.pipe.vae.latent_shape..., 1)
    initial_noise = repeat(noise, 1, 1, 1, count)
    return text_to_image(rng, fit.pipe, prompts, fit.ps, fit.st; initial_noise,
                         guidance_scale, negative_prompts, sampler, timesteps)
end

function save_grid(path, images; zoom=5)
    endswith(lowercase(path), ".png") || throw(ArgumentError("expected an output .png path"))
    isdir(path) && throw(ArgumentError("image path is a directory"))
    mkpath(dirname(abspath(path)))
    rgb = RGB.(images[:, :, 1, :], images[:, :, 2, :], images[:, :, 3, :])
    save(path, repeat(reshape(rgb, size(images, 1), :); inner=(zoom, zoom)))
    return path
end

function check_training_pairs(fit, data, output_dir)
    # This diagnostic uses the training pairs. It is not a generalization score.
    (; pipe, ps, st) = fit
    batch = image_caption_batch(data)
    images = batch.images
    text = clip_tokenize(pipe.tokenizer, batch.captions; max_length=pipe.clip.max_length)
    scores, _ = pipe.clip((images, text.ids, text.mask), ps.clip, Lux.testmode(st.clip))
    matches = count(i -> argmax(scores.logits[i, :]) == i, 1:length(data))
    posterior, state = encode(pipe.vae, images, ps.vae, Lux.testmode(st.vae))
    logits, _ = decode(pipe.vae, posterior.mean, ps.vae, state)
    reconstructed = sigmoid.(logits)
    generated = generate(fit, batch.captions)
    # For each batch item, stack input, reconstruction and sample vertically.
    rows = cat(images, reconstructed, generated; dims=1)
    save_grid(joinpath(output_dir, "comparison.png"), rows)
    save_grid(joinpath(output_dir, "samples.png"), generated)
    reconstruction_mse = mean(abs2, images .- reconstructed)
    sample_mse = mean(abs2, images .- generated)
    println("Training pairs matched ", matches, "/", length(data),
            ", reconstruction MSE ", reconstruction_mse, ", generated MSE ", sample_mse)
    return (; generated, matches, reconstruction_mse, sample_mse)
end

function demo(; output_dir=OUT, kwargs...)
    manifest = PhotoCaptions.prepare()
    fit = train(manifest; kwargs...)
    path = save_model(joinpath(output_dir, "model.jls"), fit)
    restored = load_model(path)
    data = ImageCaptionDataset(manifest; image_size=fit.pipe.vae.input_shape[1:2])
    report = check_training_pairs(restored, data, output_dir)
    println("Generated images and model saved in ", output_dir)
    return (; fit, report)
end

function run_cli(args)
    if args == ["demo"]
        return demo()
    elseif length(args) == 3 && args[1] == "train"
        endswith(args[3], ".jls") || throw(ArgumentError("expected a .jls checkpoint path"))
        return save_model(args[3], train(args[2]))
    elseif length(args) >= 4 && args[1] == "generate"
        fit = load_model(args[2])
        return save_grid(args[3], generate(fit, args[4:end]))
    end
    throw(ArgumentError("usage: demo | train MANIFEST MODEL.jls | generate MODEL.jls OUT.png PROMPT..."))
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && StableDiffusionExample.run_cli(ARGS)
