#!/usr/bin/env julia
# julia --project=. scripts/run_flint.jl MODEL_DIR [--prompt TEXT] [--device cpu|cuda]
using LifeAI
using BFloat16s: BFloat16
using JSON3
using Random

# Import at top level before main's world age, only when CUDA is requested.
if any(i -> ARGS[i] == "--device" && i < length(ARGS) && ARGS[i+1] == "cuda", eachindex(ARGS))
    using CUDA
end

function main(args)
    isempty(args) && error("Usage: run_flint.jl MODEL_DIR [--prompt TEXT] [--device cpu|cuda] [--scheme float|int8|int4|nvfp4] [--nvfp4-backend auto|native|reference] [--activation-scaling global|token] [--grouped-decode auto|off] [--routing host|device] [--portable-device cuda|cpu|reconstruct] [--float-dtype f32|bf16] [--cuda-graph on|off] [--group N] [--max-new-tokens 128] [--temperature 1.0] [--seed 42] [--save-quantized DIR] [--raw]")
    path = args[1]
    default_scheme = is_hf_flint_nvfp4(path) ? "nvfp4" : "int4"
    options = Dict("prompt" => "请用中文简要介绍你自己。", "device" => "cpu", "scheme" => default_scheme, "nvfp4-backend" => "auto", "activation-scaling" => "global", "grouped-decode" => "auto", "routing" => "host", "portable-device" => "cuda", "float-dtype" => "f32", "cuda-graph" => "off", "group" => "", "max-new-tokens" => "128", "temperature" => "1.0", "seed" => "42")
    raw = false
    i = 2
    while i <= length(args)
        if args[i] == "--raw"
            raw = true
            i += 1
        else
            startswith(args[i], "--") && i < length(args) || error("Invalid CLI argument: $(args[i])")
            key = args[i][3:end]
            key in (keys(options)..., "save-quantized") || error("Unknown option --$key")
            options[key] = args[i+1]
            i += 2
        end
    end
    options["device"] in ("cpu", "cuda") || error("--device must be cpu or cuda")
    options["nvfp4-backend"] in ("auto", "native", "reference") || error("--nvfp4-backend must be auto, native, or reference")
    options["grouped-decode"] in ("auto", "off") || error("--grouped-decode must be auto or off")
    options["routing"] in ("host", "device") || error("--routing must be host or device")
    device_routing = options["routing"] == "device"
    options["cuda-graph"] in ("on","off") || error("--cuda-graph must be on or off")
    cuda_graph = options["cuda-graph"] == "on"
    cuda_graph && !device_routing && error("--cuda-graph on requires --routing device")
    if device_routing
        options["device"] == "cuda" && options["nvfp4-backend"] != "reference" &&
            options["grouped-decode"] == "auto" || error("--routing device requires native grouped CUDA decode")
    end
    options["portable-device"] in ("cuda","cpu","reconstruct") ||
        error("--portable-device must be cuda, cpu or reconstruct")
    options["float-dtype"] in ("f32","bf16") || error("--float-dtype must be f32 or bf16")
    dtype = options["float-dtype"] == "bf16" ? BFloat16 : Float32
    portable_device = Symbol(options["portable-device"])
    activation_scaling = Symbol(options["activation-scaling"])
    grouped_decode = options["grouped-decode"] == "auto"
    portable_device !== :cuda && (options["nvfp4-backend"] == "reference" || options["device"] != "cuda") &&
        error("--portable-device requires the native NVFP4 backend")
    options["activation-scaling"] in ("global", "token") || error("--activation-scaling must be global or token")
    options["activation-scaling"] == "token" && options["device"] != "cuda" && error("token activation scaling requires --device cuda")
    options["nvfp4-backend"] == "native" && options["device"] != "cuda" && error("native NVFP4 GEMM requires --device cuda")
    scheme = Symbol(options["scheme"])
    scheme in (:float, :int8, :int4, :nvfp4) || error("--scheme must be float, int8, int4, or nvfp4")
    default_scheme == "nvfp4" && scheme !== :nvfp4 && error("An already-quantized Flint checkpoint requires --scheme nvfp4")
    count = parse(Int, options["max-new-tokens"])
    temperature = parse(Float32, options["temperature"])
    seed = parse(Int, options["seed"])
    group = isempty(options["group"]) ? (scheme === :nvfp4 ? 16 : 128) : parse(Int, options["group"])
    count >= 0 || error("--max-new-tokens must be nonnegative")
    isfinite(temperature) && temperature >= 0 || error("--temperature must be finite and nonnegative")
    group > 0 || error("--group must be positive")
    scheme != :int4 || iseven(group) || error("INT4 --group must be even")
    scheme != :nvfp4 || group == 16 || error("NVFP4 --group must be 16")
    raw && isempty(options["prompt"]) && error("--raw prompt must not be empty")
    device = identity
    if options["device"] == "cuda"
        CUDA.functional() || error("CUDA is not functional")
        CUDA.allowscalar(false)
        device = CUDA.cu
    end
    started = time()
    artifact = isfile(joinpath(path,"manifest.json"))
    cuda_graph && !artifact && dtype !== BFloat16 &&
        error("--cuda-graph on requires --float-dtype bf16 for Hugging Face checkpoints")
    direct = !artifact && default_scheme == "nvfp4" && portable_device === :reconstruct
    bundle = if direct
        load_hf_flint_native_nvfp4(path; dtype, activation_scaling, grouped_decode, device_routing)
    elseif artifact
        load_flint_quantized(path; device)
    elseif scheme == :float
        load_hf_flint_model(path; dtype, device)
    else
        load_hf_flint_quantized(path; scheme, group, dtype, device)
    end
    if artifact && dtype === BFloat16 && eltype(bundle.parameters["model.embed_tokens.weight"]) !== dtype
        error("The requested BF16 embedding differs from the stored artifact")
    end
    has_nvfp4 = direct || any(weight -> weight isa NVFP4Weight, values(bundle.parameters))
    use_native = options["nvfp4-backend"] == "native" ||
        (options["nvfp4-backend"] == "auto" && options["device"] == "cuda" && has_nvfp4)
    if use_native
        has_nvfp4 || error("native NVFP4 GEMM requires NVFP4 weights")
        if !direct
            bundle = prepare_flint_nvfp4(bundle; activation_scaling, grouped_decode, device_routing, portable_device)
        end
    elseif device_routing || portable_device !== :cuda || activation_scaling === :token
        error("Requested routing, storage or activation scaling requires native NVFP4 GEMM")
    end
    load_seconds = time() - started
    if haskey(options, "save-quantized")
        save_flint_quantized(options["save-quantized"], bundle)
    end
    tokenizer = load_hf_flint_tokenizer(path)
    prompt = raw ? options["prompt"] : [(role="user", content=options["prompt"])]
    started = time()
    result = generate_flint(bundle, tokenizer, prompt;
        max_new_tokens=count, temperature, rng=Xoshiro(seed), cuda_graph)
    backend_stats = flint_native_fp4_stats(bundle)
    JSON3.write(stdout, (text=result.text, token_ids=result.token_ids,
        generated_tokens=length(result.token_ids), load_seconds=load_seconds,
        generation_seconds=time()-started, parameter_bytes=quantized_parameter_bytes(bundle.parameters),
        device=options["device"], routing=options["routing"], cuda_graph=cuda_graph, nvfp4_backend=backend_stats.backend,
        activation_scaling=use_native ? options["activation-scaling"] : "none",
        embedding_dtype=String(nameof(eltype(bundle.parameters["model.embed_tokens.weight"]))),
        portable_device=use_native ? options["portable-device"] : "none",
        gpu_weight_bytes=backend_stats.gpu_weight_bytes,
        host_portable_weight_bytes=backend_stats.host_portable_weight_bytes,
        native_fp4_calls=backend_stats.native_calls, grouped_fp4_calls=backend_stats.grouped_calls))
    println()
end
if abspath(PROGRAM_FILE) == @__FILE__
    main(ARGS)
end
