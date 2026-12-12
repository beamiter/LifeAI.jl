#!/usr/bin/env julia
# Time native batch-one prefill and fixed-token decode, then record full-vocabulary parity evidence.
using BFloat16s: BFloat16
using CUDA, JSON3, LifeAI, SHA
using LinearAlgebra: BLAS

function synchronized(f)
    CUDA.synchronize()
    started = time_ns()
    result = f()
    CUDA.synchronize()
    return result, (time_ns() - started) / 1e9
end

function process_vram_mib()
    command = `nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits`
    for row in readlines(command)
        fields = strip.(split(row, ','))
        if length(fields) == 2 && tryparse(Int, fields[1]) == getpid()
            return tryparse(Int, fields[2])
        end
    end
    return nothing
end

function prefill(bundle, cache, prompt, capacity, chunk_size)
    result = nothing
    for start in 1:chunk_size:length(prompt)
        stop = min(start + chunk_size - 1, length(prompt))
        result = hf_flint_forward(bundle.model, bundle.parameters, view(prompt, start:stop);
            cache, cache_capacity=capacity, last_only=true, output_logits=stop == length(prompt))
    end
    return result
end

function timed_request(bundle, prompt, continuation, chunk_size; cuda_graph=false)
    cache = FlintKVCache(bundle.model)
    capacity = length(prompt) + length(continuation)
    _, prefill_s = synchronized(() -> prefill(bundle, cache, prompt, capacity, chunk_size))
    if cuda_graph
        # Include graph preparation, the first plain token, capture and
        # instantiation in request latency. Report steady replay separately.
        started = time_ns()
        graph = LifeAI._flint_decode_graph(bundle.model,bundle.parameters,cache,capacity)
        LifeAI._flint_graph_step!(graph,first(continuation))
        CUDA.synchronize()
        captured = time_ns()
        for id in Iterators.drop(continuation,1)
            LifeAI._flint_graph_step!(graph,id)
        end
        CUDA.synchronize()
        finished = time_ns()
        @assert graph.position == capacity
        return (; prefill_s, decode_s=(finished-started)/1e9,
            setup_and_first_s=(captured-started)/1e9, replay_s=(finished-captured)/1e9)
    end
    _, decode_s = synchronized() do
        for step in eachindex(continuation)
            hf_flint_forward(bundle.model, bundle.parameters, view(continuation, step:step);
                cache, cache_capacity=capacity, last_only=true)
        end
        nothing
    end
    @assert cache.tokens == capacity
    return (; prefill_s, decode_s)
end

function logits_request(bundle, prompt, continuation, chunk_size, path; cuda_graph=false)
    cache = FlintKVCache(bundle.model)
    capacity = length(prompt) + length(continuation)
    top1_ids = Int[]
    open(path, "w") do io
        logits = vec(Array(prefill(bundle, cache, prompt, capacity, chunk_size)))
        all(isfinite, logits) || error("nonfinite prefill logits")
        push!(top1_ids, argmax(logits) - 1)
        write(io, logits)
        graph = cuda_graph ? LifeAI._flint_decode_graph(bundle.model,bundle.parameters,cache,capacity) : nothing
        for step in eachindex(continuation)
            result = if cuda_graph
                LifeAI._flint_graph_step!(graph,continuation[step])
            else
                hf_flint_forward(bundle.model,bundle.parameters,view(continuation,step:step);
                    cache,cache_capacity=capacity,last_only=true)
            end
            logits = vec(Array(result))
            all(isfinite, logits) || error("nonfinite decode logits")
            push!(top1_ids, argmax(logits) - 1)
            write(io, logits)
        end
    end
    return top1_ids
end

function save_report(path, report)
    temporary = path * ".part"
    open(temporary, "w") do io
        JSON3.pretty(io, report)
        println(io)
    end
    mv(temporary, path; force=true)
end

function benchmark_backend(bundle, tokenizer, fixture, report_path, load_s, prepare_s, revision; fixture_sha256)
    GC.gc(true)
    CUDA.reclaim()
    resident_vram_mib = process_vram_mib()
    cases, quality = [], []
    report = Dict{String,Any}(
        "schema_version" => 1, "backend" => "LifeAI w4a4", "device" => CUDA.name(CUDA.device()),
        "julia" => string(VERSION), "cuda_jl" => string(pkgversion(CUDA)), "nvfp4_revision" => revision,
        "weight_dtype" => "NVFP4", "activation_dtype" => "FP4",
        "kv_dtype" => "Float32", "load_s" => load_s, "prepare_s" => prepare_s,
        "fixture_sha256" => fixture_sha256, "resident_vram_mib" => resident_vram_mib,
        "prompt_chunk_size" => fixture.chunk_size, "vocab_size" => bundle.model.vocab_size,
        "cases" => cases, "quality" => quality, "complete" => false,
        "timing" => "Fresh cache; full GC before each trial, CUDA synchronization around each phase; exactly one warmup per shape. Fixed token IDs, no sampling or host logits copy in timing.",
    )
    save_report(report_path, report)
    for item in fixture.cases
        name = String(item.name)
        prompt = Int.(item.prompt_ids) .+ 1
        continuation = Int.(item.continuation_ids) .+ 1
        length(continuation) == fixture.decode_steps || error("incorrect continuation length for $name")
        chunk_size = Int(fixture.chunk_size)
        trial_fn = () -> timed_request(bundle, prompt, continuation, chunk_size)
        GC.gc(true)
        warmup = trial_fn()
        println(name, " warmup ", JSON3.write(warmup)); flush(stdout)
        trials = NamedTuple[]
        for repeat in 1:fixture.repeats
            GC.gc(true)
            timings = trial_fn()
            push!(trials, merge(timings, (; process_vram_mib=process_vram_mib())))
            println(name, " ", repeat, " ", JSON3.write(last(trials))); flush(stdout)
        end
        GC.gc(true)
        logits_file = "w4a4-$(name)-logits.f32"
        top1_ids = logits_request(bundle, prompt, continuation, chunk_size, joinpath(dirname(report_path), logits_file))
        push!(cases, (; name, prompt_tokens=length(prompt), decode_steps=length(continuation),
            trials, top1_ids, logits_file, logits_steps=collect(0:length(continuation))))
        save_report(report_path, report)
    end
    for item in fixture.quality_cases
        ids = Int.(item.prompt_ids) .+ 1
        output = generate_flint_tokens(bundle, ids; max_new_tokens=Int(fixture.quality_tokens), temperature=0f0)
        text = decode(tokenizer, output; skip_special_tokens=true, errors=:replace)
        push!(quality, (; name=String(item.name), token_ids=output .- 1, text))
    end
    report["native_fp4_stats"] = flint_native_fp4_stats(bundle)
    report["complete"] = true
    save_report(report_path, report)
    return nothing
end


function run_flint_benchmark(model_dir, fixture_path, output_dir)
    mkpath(output_dir)
    BLAS.set_num_threads(2)
    CUDA.functional() || error("CUDA unavailable")
    CUDA.allowscalar(false)
    fixture_bytes = read(fixture_path)
    fixture = JSON3.read(fixture_bytes)
    tokenizer_sha = open(sha256, joinpath(model_dir, "tokenizer.json"))
    bytes2hex(tokenizer_sha) == fixture.tokenizer_sha256 || error("fixture and checkpoint use different tokenizers")
    marker = joinpath(model_dir, ".verified-download.json")
    revision = isfile(marker) ? String(JSON3.read(read(marker)).revision) : nothing
    on_progress = (name, index, total) -> begin
        if index % 8192 == 0 || index == total
            println("Flint tensors ", index, "/", total)
            flush(stdout)
        end
    end
    bundle, load_s = synchronized(() -> load_hf_flint_nvfp4(model_dir; dtype=BFloat16, device=CUDA.cu, on_progress))
    tokenizer = load_hf_flint_tokenizer(model_dir)
    GC.gc(true)
    CUDA.reclaim()
    native, prepare_s = synchronized(() -> prepare_flint_nvfp4(bundle; activation_scaling=:token, portable_device=:cuda, on_progress))
    benchmark_backend(native, tokenizer, fixture, joinpath(output_dir, "lifeai-w4a4.json"), load_s, prepare_s,
        revision; fixture_sha256=bytes2hex(sha256(fixture_bytes)))
    return nothing
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 3 || error("Usage: benchmark_flint_1_1.jl MODEL_DIR FIXTURE_JSON OUTPUT_DIR")
    run_flint_benchmark(ARGS...)
end
