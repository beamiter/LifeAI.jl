#!/usr/bin/env julia
using CUDA, JSON3, LifeAI
using LinearAlgebra: BLAS
using Statistics: median

function synchronized_elapsed(f)
    CUDA.synchronize()
    started = time_ns()
    result = nothing
    gpu_allocated_bytes = CUDA.@allocated result = f()
    CUDA.synchronize()
    return result, (time_ns() - started) / 1e9, gpu_allocated_bytes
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

function snapshot_logits(logits)
    values = vec(Array(logits))
    all(isfinite, values) || error("Encountered non-finite logits")
    return values
end

function measure_request(model, fixture, capacity; chunk_size, decode_steps, capture)
    prompt = Int.(fixture.prompt) .+ 1
    continuation = Int.(fixture.continuation) .+ 1
    cache, cache_setup_s, cache_setup_gpu_allocated_bytes = synchronized_elapsed() do
        Inkling2MiniCache(model; capacity)
    end
    logits, prefill_s, prefill_gpu_allocated_bytes = synchronized_elapsed() do
        result = nothing
        for start in 1:chunk_size:length(prompt)
            last = min(length(prompt), start + chunk_size - 1)
            result = inkling2_forward!(cache, prompt[start:last]; last_only=true)
        end
        result
    end
    prefill_logits = capture ? snapshot_logits(logits) : nothing
    prefill_vram_mib = capture ? process_vram_mib() : nothing
    logits, decode_s, decode_gpu_allocated_bytes = synchronized_elapsed() do
        result = nothing
        for step in 1:decode_steps
            result = inkling2_forward!(cache, continuation[step:step]; last_only=true)
        end
        result
    end
    decode_logits = capture ? snapshot_logits(logits) : nothing
    decode_vram_mib = capture ? process_vram_mib() : nothing
    @assert cache.position == length(prompt) + decode_steps
    metrics = (; cache_setup_s, prefill_s, decode_s, prefill_vram_mib, decode_vram_mib,
        cache_setup_gpu_allocated_bytes, prefill_gpu_allocated_bytes, decode_gpu_allocated_bytes,
        prefill_id=capture ? argmax(prefill_logits) - 1 : nothing,
        decode_id=capture ? argmax(decode_logits) - 1 : nothing)
    return metrics, prefill_logits, decode_logits
end

function report(label, data)
    println(stderr, label, " ", JSON3.write(data))
    flush(stderr)
end

function write_results(output_path, summary)
    temporary_path = output_path * ".tmp"
    open(temporary_path, "w") do io
        write(io, JSON3.write(summary))
    end
    mv(temporary_path, output_path; force=true)
end

function run(model_path, fixture_path, output_prefix, expert_backend)
    BLAS.set_num_threads(2)
    CUDA.functional() || error("CUDA is unavailable")
    CUDA.allowscalar(false)
    fixtures = JSON3.read(read(fixture_path, String))
    model, load_s, load_gpu_allocated_bytes = synchronized_elapsed() do
        load_hf_inkling2_mini(model_path; device=CUDA.cu, expert_backend,
            on_layer=(i,n) -> (i % 6 == 0 && report("Loaded layers", (; i, n))))
    end
    GC.gc(true)
    CUDA.reclaim()
    loaded_vram_mib = process_vram_mib()
    cases = []
    git_commit = readchomp(`git -C $(dirname(pathof(LifeAI))) rev-parse HEAD`)
    summary = (; backend="LifeAI.jl", git_commit, expert_backend,
        julia=string(VERSION), cuda_jl=string(pkgversion(CUDA)),
        gpu=CUDA.name(CUDA.device()), model_path, loaded_vram_mib, load_s, load_gpu_allocated_bytes,
        chunk_size=fixtures.chunk_size, decode_steps=fixtures.decode_steps,
        warmup_decode_steps=fixtures.warmup_decode_steps, repeats=fixtures.repeats, cases)
    report("Loaded model", summary)
    output_path = output_prefix * ".json"
    write_results(output_path, merge(summary, (; complete=false)))
    for fixture in fixtures.cases
        n = length(fixture.prompt)
        capacity = n + fixtures.decode_steps
        report("Warmup context", (; prompt_tokens=n))
        warmup, _, _ = measure_request(model, fixture, capacity;
            chunk_size=fixtures.chunk_size, decode_steps=fixtures.warmup_decode_steps, capture=false)
        report("Warmup complete", (; prompt_tokens=n, warmup))
        samples = []
        for repeat in 1:fixtures.repeats
            metrics, prefill, decode = measure_request(model, fixture, capacity;
                chunk_size=fixtures.chunk_size, decode_steps=fixtures.decode_steps, capture=true)
            if repeat == 1
                write(output_prefix * "-n$n-prefill.f32", Float32.(prefill))
                write(output_prefix * "-n$n-decode.f32", Float32.(decode))
            end
            push!(samples, metrics)
            report("Measured context", (; prompt_tokens=n, repeat, metrics))
        end
        median_prefill_s = median(getproperty.(samples, :prefill_s))
        median_decode_s = median(getproperty.(samples, :decode_s))
        push!(cases, (; prompt_tokens=n, warmup, samples, median_prefill_s, median_decode_s,
            median_prefill_gpu_allocated_bytes=median(getproperty.(samples, :prefill_gpu_allocated_bytes)),
            median_decode_gpu_allocated_bytes=median(getproperty.(samples, :decode_gpu_allocated_bytes)),
            prefill_tokens_s=n/median_prefill_s, decode_tokens_s=fixtures.decode_steps/median_decode_s))
        write_results(output_path, merge(summary, (; complete=false)))
    end
    write_results(output_path, merge(summary, (; complete=true)))
end

length(ARGS) == 4 || error("Usage: benchmark_inkling2_long_cache.jl MODEL_DIR FIXTURE_JSON OUTPUT_PREFIX EXPERT_BACKEND")
run(ARGS[1], ARGS[2], ARGS[3], Symbol(ARGS[4]))

