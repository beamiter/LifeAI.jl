# julia --project=. examples/text_to_image.jl [--save PATH | --load PATH] [红横纹 蓝竖纹 ...]
# Only load trusted local Julia files written under the same project and Julia version.
module TextToImageExample

using LifeAI: CLIP, TextDiT, TextToImagePipeline, clip_tokenize, clip_loss,
    clip_text_condition, fit_byte_bpe, vocab_size, cosine_diffusion_schedule,
    ddpm_training_batch, ddpm_loss, text_to_image
using Lux, Random
using Serialization: serialize, deserialize
using ColorTypes: RGB
using FileIO, ImageIO
import Optimisers, Zygote

const PROMPTS = ["红横纹", "蓝横纹", "红竖纹", "蓝竖纹"]

# Paired supervision only. Sampling uses the trained text and diffusion models.
function stripes(rng)
    red, blue = (0.95f0, 0.14f0, 0.23f0), (0.10f0, 0.32f0, 0.93f0)
    images = Array{Float32}(undef, 8, 8, 3, 4)
    for b in 1:4, j in 1:8, i in 1:8
        ink = isodd(b) ? red : blue
        row = b <= 2 ? i : j
        images[i, j, :, b] .= mod(row - 1, 4) < 2 ? ink : (0.96f0, 0.96f0, 0.93f0)
    end
    return clamp.(images .+ 0.025f0 .* randn(rng, Float32, size(images)), 0f0, 1f0)
end

function train_clip(rng, model, tokenizer, steps)
    ps, st = Lux.setup(rng, model)
    opt = Optimisers.setup(Optimisers.Adam(0.003f0), ps)
    text = clip_tokenize(tokenizer, PROMPTS; max_length=model.max_length)
    heldout = (stripes(rng), text.ids, text.mask)
    evaluate(p, s) = first(model(heldout, p, Lux.testmode(s))).logits
    before = clip_loss(evaluate(ps, st))
    for _ in 1:steps
        batch = (stripes(rng), text.ids, text.mask)
        (_, st), gradients = Zygote.withgradient(ps) do params
            out, next = model(batch, params, st)
            return clip_loss(out.logits), next
        end
        opt, ps = Optimisers.update(opt, ps, only(gradients))
    end
    logits = evaluate(ps, st)
    after = clip_loss(logits)
    hits = count(i -> argmax(logits[i, :]) == i, axes(logits, 1))
    println("CLIP loss ", before, " -> ", after, ", image-to-text matches ", hits, "/4")
    flush(stdout)
    return (; ps, st, before, after, hits)
end

# Precompute both the positive and empty prompts once with frozen CLIP.
select_text(bank, ids) = (; tokens=bank.tokens[:, :, ids], mask=bank.mask[:, ids])

function train_denoiser(rng, model, schedule, bank, steps)
    ps, st = Lux.setup(rng, model)
    opt = Optimisers.setup(Optimisers.Adam(0.004f0), ps)
    probe_text = select_text(bank, 1:4)
    noisy() = ddpm_training_batch(rng, schedule, 2f0 .* stripes(rng) .- 1f0; prediction_type=:sample)
    probe = noisy()
    score(p, s) = first(ddpm_loss(model, probe, p, Lux.testmode(s); condition=probe_text))
    before = score(ps, st)
    for _ in 1:steps
        batch = noisy()
        # The fifth column is the empty prompt, independent of stripe attributes.
        condition = select_text(bank, ifelse.(rand(rng, Float32, 4) .< 0.12f0, 5, 1:4))
        (_, st), gradients = Zygote.withgradient(ps) do params
            ddpm_loss(model, batch, params, st; condition)
        end
        opt, ps = Optimisers.update(opt, ps, only(gradients))
    end
    after = score(ps, st)
    println("TextDiT held-out clean image MSE ", before, " -> ", after)
    return (; ps, st, before, after)
end

function train(; clip_steps=40, diffusion_steps=120)
    rng = Xoshiro(181)
    # Learn byte merges within Chinese characters, never entire descriptions.
    tokenizer = fit_byte_bpe(["红", "蓝", "横", "竖", "纹"]; min_frequency=1)
    clip = CLIP(; vocab_size=vocab_size(tokenizer), max_length=16, image_size=8,
                patch_size=4, d_model=16, num_heads=2, num_layers=1, embed_dim=16, mlp_ratio=2)
    aligned = train_clip(rng, clip, tokenizer, clip_steps)
    bank, _ = clip_text_condition(clip, tokenizer, [PROMPTS; ""], aligned.ps, Lux.testmode(aligned.st))
    model = TextDiT(; image_size=8, in_channels=3, patch_size=4, d_model=32, num_heads=4,
                    num_layers=1, context_dim=clip.d_model, time_dim=16, mlp_ratio=2)
    schedule = cosine_diffusion_schedule(12)
    learned = train_denoiser(Xoshiro(182), model, schedule, bank, diffusion_steps)
    pipe = TextToImagePipeline(tokenizer, clip, model, schedule; prediction_type=:sample)
    ps = (; clip=aligned.ps, denoiser=learned.ps)
    st = (; clip=aligned.st, denoiser=learned.st)
    return (; pipe, ps, st, aligned, learned)
end

function generate(fit, prompts=PROMPTS; seed=183, guidance_scale=1.4f0)
    # All prompts start from exactly the same noise for a controlled comparison.
    rng = Xoshiro(seed)
    n = prompts isa AbstractString ? 1 : length(prompts)
    noise = repeat(randn(rng, Float32, 8, 8, 3, 1), 1, 1, 1, n)
    return text_to_image(rng, fit.pipe, prompts, fit.ps, fit.st; guidance_scale,
                         sampler=:ddim, timesteps=12:-2:2, initial_noise=noise)
end

function save_grid(images, path)
    rgb = RGB.(images[:, :, 1, :], images[:, :, 2, :], images[:, :, 3, :])
    # Nearest-neighbor enlargement makes the original 8 × 8 pixels visible.
    grid = reshape(rgb, size(images, 1), :)
    mkpath(dirname(abspath(path)))
    save(path, repeat(grid; inner=(24, 24)))
    return path
end

function main(prompts=PROMPTS; seed=183, guidance_scale=1.4f0,
              output=joinpath("artifacts", "text_to_image", "samples.png"),
              load_path=nothing, save_path=nothing, kwargs...)
    for path in (load_path, save_path)
        !isnothing(path) && abspath(path) == abspath(output) &&
            throw(ArgumentError("use distinct paths for model weights and the output PNG"))
    end
    if isnothing(load_path)
        fit = train(; kwargs...)
    else
        isempty(kwargs) || throw(ArgumentError("training options require a new model"))
        # The caller explicitly supplies a trusted Julia serialization file.
        fit = deserialize(load_path)
    end
    images = generate(fit, prompts; seed, guidance_scale)
    save_grid(images, output)
    if !isnothing(save_path)
        mkpath(dirname(abspath(save_path)))
        serialize(save_path, (; fit.pipe, fit.ps, fit.st))
    end
    println("Prompts in left-to-right order ", prompts, " -> ", output)
    return (; fit, images)
end

function run_cli(args)
    if !isempty(args) && startswith(first(args), "--")
        length(args) >= 2 && first(args) in ("--save", "--load") ||
            throw(ArgumentError("usage: [--save PATH | --load PATH] [prompts...]"))
        prompts = length(args) == 2 ? PROMPTS : args[3:end]
        if first(args) == "--save"
            return main(prompts; save_path=args[2])
        end
        return main(prompts; load_path=args[2])
    end
    return main(isempty(args) ? PROMPTS : args)
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && TextToImageExample.run_cli(ARGS)
