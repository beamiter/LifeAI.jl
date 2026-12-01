#!/usr/bin/env julia
using LifeAI, JSON3, Random
import CUDA

function inkling2_main(args)
    usage = "run_inkling2_mini.jl MODEL_DIR [--prompt TEXT] [--image PATH] [--device cpu|cuda] " *
        "[--expert-backend packed|bf16|reference] [--max-new-tokens N] [--prefill-chunk N] " *
        "[--temperature T] [--seed N] [--reasoning-effort LEVEL]"
    if isempty(args) || first(args) in ("--help", "-h")
        println(usage)
        return
    end
    model_dir = first(args)
    options = Dict("prompt" => "Explain grouped-query attention in two sentences.",
        "device" => "cuda", "expert-backend" => "packed", "max-new-tokens" => "128",
        "prefill-chunk" => string(LifeAI._INKLING2_PREFILL_CHUNK),
        "temperature" => "0", "seed" => "42", "reasoning-effort" => "high")
    images = String[]
    iseven(length(args)-1) || error(usage)
    for i in 2:2:length(args)
        startswith(args[i], "--") || error(usage)
        key = args[i][3:end]
        if key == "image"
            push!(images, args[i+1])
        else
            haskey(options, key) || error("unknown Inkling 2 option --$key")
            options[key] = args[i+1]
        end
    end
    device = options["device"]
    device in ("cpu", "cuda") || error("--device must be cpu or cuda")
    if device == "cuda"
        CUDA.functional() || error("CUDA is unavailable")
        CUDA.allowscalar(false)
    end
    tokenizer = load_hf_inkling2_tokenizer(model_dir)
    model = load_hf_inkling2_mini(model_dir; device=device == "cuda" ? CUDA.cu : identity,
        vision=!isempty(images), expert_backend=Symbol(options["expert-backend"]), on_layer=(i,n) -> (i % 6 == 0 && println(stderr, "Loaded $i/$n decoder layers")))
    answer = generate_inkling2(model, tokenizer, options["prompt"]; images,
        max_new_tokens=parse(Int, options["max-new-tokens"]), prefill_chunk=parse(Int, options["prefill-chunk"]),
        temperature=parse(Float32, options["temperature"]), rng=Xoshiro(parse(Int, options["seed"])),
        reasoning_effort=options["reasoning-effort"])
    println(JSON3.write(answer))
end

if abspath(PROGRAM_FILE) == @__FILE__
    inkling2_main(ARGS)
end
