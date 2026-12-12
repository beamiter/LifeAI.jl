#!/usr/bin/env julia
# Paired native W4A4 prefill comparison in one process on one resident model.
# Run this script in a dedicated Julia process. Its dispatch probe is process-local.
abspath(PROGRAM_FILE) == (@__FILE__) || error("Run benchmark_flint_prefill.jl as a standalone script")
include("benchmark_flint_1_1.jl")
include("profile_flint_decode.jl")
using Random, Statistics

const USE_REFERENCE = Ref(false)
const BUCKET_CALLS = Ref(0)
const MODES = ("before", "after")

# Narrow the method only for this benchmark. The production CUDA implementation
# remains accessible through invoke. Single-token decode never uses this hook.
function LifeAI._flint_prefill_experts(parameters, prefix, x::CUDA.CuMatrix{Float32},
        routes::NamedTuple, experts::Int)
    BUCKET_CALLS[] += 1
    if USE_REFERENCE[]
        return LifeAI._flint_prefill_experts_reference(parameters, prefix, x, routes, experts)
    end
    return invoke(LifeAI._flint_prefill_experts, Tuple{Any,Any,CUDA.CuMatrix{Float32},Any,Any},
        parameters, prefix, x, routes, experts)
end

function profile_sparse_layer(bundle, root)
    input = CUDA.cu(randn(Xoshiro(20261212), Float32, bundle.model.hidden_size, 4096))
    layer() = LifeAI._flint_feedforward(bundle.model, bundle.parameters, "model.layers.2.mlp.", input, 3)
    digest(x) = bytes2hex(sha256(reinterpret(UInt8, vec(Array(x)))))
    times = Dict(k => Float64[] for k in MODES)
    reference = nothing
    for i in 0:7, mode in (isodd(i) ? MODES : reverse(MODES))
        USE_REFERENCE[] = mode == "before"
        GC.gc(true)
        result, seconds = synchronized(layer)
        hash = digest(result)
        reference === nothing && (reference = hash)
        hash == reference || error("layer parity failed")
        i > 0 && push!(times[mode], seconds*1000)
    end
    for mode in MODES
        USE_REFERENCE[] = mode == "before"
        trace = CUDA.@profile external=false trace=true raw=true begin
            layer()
            CUDA.synchronize()
        end
        save_flint_step_trace(joinpath(root, mode, "layer.trace.json"), trace,
            (; tokens=4096, layer=3, activation="randn Float32 Xoshiro(20261212)",
             input_sha256=digest(input), output_sha256=reference, device=CUDA.name(CUDA.device())))
        save_report(joinpath(root, mode, "layer.json"), (; trials_ms=times[mode], median_ms=median(times[mode])))
        println(mode, " isolated sparse layer median ms ", median(times[mode])); flush(stdout)
    end
end

function benchmark_pair(bundle, tokenizer, fixture_bytes, root, revision)
    fixture = JSON3.read(fixture_bytes)
    chunk = Int(fixture.chunk_size)
    GC.gc(true)
    CUDA.reclaim()
    reports = Dict(mode => Dict{String,Any}(
        "schema_version"=>1, "backend"=>"LifeAI w4a4", "device"=>CUDA.name(CUDA.device()),
        "julia"=>string(VERSION), "cuda_jl"=>string(pkgversion(CUDA)), "nvfp4_revision"=>revision,
        "weight_dtype"=>"NVFP4", "activation_dtype"=>"FP4", "kv_dtype"=>"Float32",
        "fixture_sha256"=>bytes2hex(sha256(fixture_bytes)), "vocab_size"=>bundle.model.vocab_size,
        "prompt_chunk_size"=>chunk, "cases"=>Any[], "quality"=>Any[], "complete"=>false,
        "mode"=>mode, "resident_vram_mib"=>process_vram_mib(),
        "timing"=>"One resident model. One warmup per shape and mode. Alternating order, fresh KV cache, full GC before each request. GPU synchronized at phase boundaries."
    ) for mode in MODES)
    persist(k) = save_report(joinpath(root, k, "lifeai-w4a4.json"), reports[k])
    for (index, item) in enumerate(fixture.cases)
        prompt = Int.(item.prompt_ids) .+ 1
        forced = Int.(item.continuation_ids) .+ 1
        name = String(item.name)
        trials = Dict(k => NamedTuple[] for k in MODES)
        for repeat in 0:fixture.repeats
            order = iseven(index + repeat) ? MODES : reverse(MODES)
            for (position, mode) in enumerate(order)
                USE_REFERENCE[] = mode == "before"
                BUCKET_CALLS[] = 0
                GC.gc(true)
                trial = timed_request(bundle, prompt, forced, chunk)
                BUCKET_CALLS[] > 0 || error("no sparse prefill calls")
                println(name, " ", repeat, " ", mode, " ", JSON3.write(trial)); flush(stdout)
                repeat == 0 && continue
                push!(trials[mode], merge(trial, (; position, sparse_calls=BUCKET_CALLS[],
                    process_vram_mib=process_vram_mib())))
            end
        end
        hashes = String[]
        for mode in MODES
            USE_REFERENCE[] = mode == "before"
            GC.gc(true)
            logits_file = "w4a4-$(name)-logits.f32"
            path = joinpath(root, mode, logits_file)
            top1_ids = logits_request(bundle, prompt, forced, chunk, path)
            push!(hashes, bytes2hex(open(sha256, path)))
            push!(reports[mode]["cases"], (; name, prompt_tokens=length(prompt),
                decode_steps=length(forced), trials=trials[mode], top1_ids, logits_file,
                logits_steps=collect(0:length(forced))))
            persist(mode)
        end
        hashes[1] == hashes[2] || error("logits differ at $name")
        println(name, " bitwise identical ", first(hashes)); flush(stdout)
    end
    for mode in MODES
        USE_REFERENCE[] = mode == "before"
        for item in fixture.quality_cases
            prompt = Int.(item.prompt_ids) .+ 1
            ids = generate_flint_tokens(bundle, prompt; max_new_tokens=Int(fixture.quality_tokens), temperature=0f0)
            text = decode(tokenizer, ids; skip_special_tokens=true, errors=:replace)
            push!(reports[mode]["quality"], (; name=String(item.name), token_ids=ids .- 1, text))
        end
        reports[mode]["complete"] = true
        persist(mode)
    end
    reports["before"]["quality"] == reports["after"]["quality"] || error("greedy mismatch")
    profile_sparse_layer(bundle, root)
end

function main(model_dir, fixture_file, root)
    BLAS.set_num_threads(2)
    CUDA.functional() && native_nvfp4_supported() || error("native NVFP4 requires Blackwell")
    CUDA.allowscalar(false)
    fixture_bytes = read(fixture_file)
    @assert bytes2hex(open(sha256, joinpath(model_dir, "tokenizer.json"))) == JSON3.read(fixture_bytes).tokenizer_sha256
    revision = String(JSON3.read(read(joinpath(model_dir, ".verified-download.json"))).revision)
    mkpath(root)
    for mode in MODES
        mkdir(joinpath(root,mode))
    end
    on_progress = (name,index,total) -> if index % 8192 == 0 || index == total
        println("Flint tensors ",index,"/",total); flush(stdout)
    end
    bundle = load_hf_flint_nvfp4(model_dir; dtype=BFloat16, device=CUDA.cu, on_progress)
    tokenizer = load_hf_flint_tokenizer(model_dir)
    GC.gc(true)
    CUDA.reclaim()
    native = prepare_flint_nvfp4(bundle; activation_scaling=:token, portable_device=:cuda, on_progress)
    benchmark_pair(native, tokenizer, fixture_bytes, root, revision)
end

length(ARGS) == 3 || error("Usage: benchmark_flint_prefill.jl MODEL_DIR FIXTURE_JSON OUTPUT_DIR")
main(ARGS...)
