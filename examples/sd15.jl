# julia --project=. examples/sd15.jl download artifacts/sd15/base
# julia --project=. examples/sd15.jl demo artifacts/sd15/base artifacts/sd15/run
module SD15Example

using LifeAI: download_sd15_weights, inspect_sd15_weights, load_sd15, sd15_generate,
    train_sd15_lora, ImageCaptionDataset, _sd15_artifact_path
using FileIO, ImageIO, JSON3
using ColorTypes: RGB
using Statistics: mean
include("data/prepare_photo_captions.jl")

const DESCRIPTIONS = (
    "a close-up photograph of a brown tabby cat with green eyes",
    "a photo of coffee in a red cup on a wooden table",
    "a white rocket on the launch pad against the blue evening sky",
    "a portrait of an astronaut wearing an orange spacesuit",
)
const PROMPT = "a photograph of a red ceramic cup of cappuccino on a wooden table, soft morning light, shallow depth of field"

function save_images(path, images)
    endswith(lowercase(path), ".png") || throw(ArgumentError("expected a .png image path"))
    (ispath(path) || islink(path)) && throw(ArgumentError("image path already exists: $path"))
    mkpath(dirname(abspath(path)))
    rgb = RGB.(images[:, :, 1, :], images[:, :, 2, :], images[:, :, 3, :])
    save(path, reshape(rgb, size(images, 1), :))
    return path
end

function photos(output_dir)
    # Keep the Chinese example manifest intact. Use English for OpenAI CLIP.
    original = PhotoCaptions.prepare()
    manifest = joinpath(output_dir, "training.jsonl")
    open(manifest, "w") do io
        for (item, caption) in zip(PhotoCaptions.PHOTOS, DESCRIPTIONS)
            cp(joinpath(dirname(original), first(item)), joinpath(output_dir, first(item)))
            println(io, JSON3.write((; image=first(item), caption)))
        end
    end
    return ImageCaptionDataset(manifest; image_size=256)
end

function demo(pipe, output_dir; steps=20, resolution=512, train_steps=4)
    output_dir = _sd15_artifact_path(pipe.info.dir, output_dir)
    (ispath(output_dir) || islink(output_dir)) &&
        throw(ArgumentError("choose a new demo output directory"))
    mkpath(output_dir)
    data = photos(output_dir)
    sampling = (; seed=186, steps, width=resolution, height=resolution, guidance_scale=7.5)
    base = sd15_generate(pipe, PROMPT; sampling...)
    save_images(joinpath(output_dir, "base.png"), base.images)
    println("Base sample saved in ", base.seconds, " s"); flush(stdout)

    fit = train_sd15_lora(pipe, data, joinpath(output_dir, "photo.safetensors");
                          steps=train_steps, rank=4, learning_rate=1e-4, seed=188)
    println("LoRA training finished in ", fit.seconds, " s with ", fit.trainable_parameters,
            " trainable parameters"); flush(stdout)
    tuned = sd15_generate(pipe, PROMPT; sampling..., adapter=fit.output)
    save_images(joinpath(output_dir, "adapted.png"), tuned.images)
    save_images(joinpath(output_dir, "comparison.png"), cat(base.images, tuned.images; dims=4))

    mae = mean(abs, base.images .- tuned.images)
    summary = (; model=pipe.info, prompt=PROMPT, sampling, fit, mae,
               base=(; base.nsfw, base.seconds, base.peak_gpu_bytes),
               adapted=(; tuned.nsfw, tuned.seconds, tuned.peak_gpu_bytes))
    open(joinpath(output_dir, "metrics.json"), "w") do io
        JSON3.pretty(io, summary)
    end
    return summary
end

function run_cli(args)
    length(args) >= 2 || throw(ArgumentError("expected COMMAND MODEL_DIR [args...]"))
    mode, dir = args[1:2]
    mode == "download" && length(args) == 2 && return download_sd15_weights(dir)
    mode == "inspect" && length(args) == 2 && return inspect_sd15_weights(dir)
    (mode == "demo" && length(args) == 3 || mode == "train" && length(args) == 4 ||
     mode == "generate" && length(args) >= 4) ||
        throw(ArgumentError("expected download DIR | inspect DIR | demo DIR NEW_DIR | train DIR JSONL OUT.safetensors | generate DIR OUT.png PROMPT..."))
    device = get(ENV, "LIFEAI_SD15_DEVICE", "auto")
    dtype = get(ENV, "LIFEAI_SD15_DTYPE", "auto")
    threads = parse(Int, get(ENV, "LIFEAI_SD15_THREADS", "0"))
    return load_sd15(dir; device, dtype, threads) do pipe
        println("Loaded ", pipe.info); flush(stdout)
        mode == "demo" && return demo(pipe, args[3])
        if mode == "train"
            data = ImageCaptionDataset(args[3]; image_size=512)
            return train_sd15_lora(pipe, data, args[4])
        end
        output = _sd15_artifact_path(pipe.info.dir, args[3])
        adapter = get(ENV, "LIFEAI_SD15_ADAPTER", nothing)
        result = sd15_generate(pipe, args[4:end]; adapter)
        save_images(output, result.images)
        return (; path=output, result.nsfw, result.seconds, result.peak_gpu_bytes)
    end
end

end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && println(SD15Example.run_cli(ARGS))
