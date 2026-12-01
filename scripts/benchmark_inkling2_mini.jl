#!/usr/bin/env julia
using CUDA, JSON3, LifeAI
using LinearAlgebra: BLAS
using Statistics: median

function timed_cuda(f)
    CUDA.synchronize()
    started = time_ns()
    result = f()
    CUDA.synchronize()
    return result, (time_ns() - started) / 1e9
end

function process_vram_mib()
    rows = readlines(`nvidia-smi --query-compute-apps=pid,used_gpu_memory --format=csv,noheader,nounits`)
    for row in rows
        fields = strip.(split(row, ','))
        length(fields) == 2 && tryparse(Int, fields[1]) == getpid() &&
            return tryparse(Int, fields[2])
    end
    return nothing
end

function measure_request(model, fixture; decode_steps, chunk_size)
    prompt = Int.(fixture.prompt) .+ 1
    continuation = Int.(fixture.continuation) .+ 1
    cache = Inkling2MiniCache(model; capacity=length(prompt)+decode_steps)
    logits, prefill = timed_cuda() do
        result = nothing
        for start in 1:chunk_size:length(prompt)
            last = min(length(prompt), start+chunk_size-1)
            result = inkling2_forward!(cache, prompt[start:last]; last_only=true)
        end
        result
    end
    first_id = argmax(vec(Array(logits))) - 1
    logits, decode = if decode_steps == 0
        (logits, 0.0)
    else
        timed_cuda() do
            result = nothing
            for step in 1:decode_steps
                result = inkling2_forward!(cache, continuation[step:step]; last_only=true)
            end
            result
        end
    end
    @assert cache.position == length(prompt)+decode_steps
    last_id = argmax(vec(Array(logits))) - 1
    return (; prefill_s=prefill, decode_s=decode, first_id, last_id)
end

function run(model_path, fixtures_path, output_path, expert_backend::Symbol=:packed)
    BLAS.set_num_threads(2)
    CUDA.functional() || error("CUDA is unavailable")
    CUDA.allowscalar(false)
    fixtures = JSON3.read(read(fixtures_path, String))
    repeats = fixtures.repeats
    steps = fixtures.decode_steps
    measure_chunk32 = get(fixtures, :measure_chunk32, true)
    model, load_s = timed_cuda() do
        load_hf_inkling2_mini(model_path; device=CUDA.cu, expert_backend,
            on_layer=(i,n) -> (i % 6 == 0 && println(stderr, "Loaded $i/$n layers")))
    end
    GC.gc(true)
    CUDA.reclaim()
    load_mib = process_vram_mib()
    cases = []
    for fixture in fixtures.cases
        n = length(fixture.prompt)
        println(stderr, "Julia warmup: $n prompt tokens")
        measure_request(model, fixture; decode_steps=min(4, steps), chunk_size=n)
        measure_chunk32 && n > 32 && measure_request(model, fixture; decode_steps=0, chunk_size=32)
        full = []
        chunk32 = []
        for i in 1:repeats
            sample = measure_request(model, fixture; decode_steps=steps, chunk_size=n)
            push!(full, sample)
            println(stderr, "Julia $n run $i ", JSON3.write(sample))
            if measure_chunk32 && n > 32
                sample32 = measure_request(model, fixture; decode_steps=0, chunk_size=32)
                push!(chunk32, sample32.prefill_s)
                println(stderr, "Julia $n chunk=32 run $i ", sample32.prefill_s)
            elseif measure_chunk32
                push!(chunk32, sample.prefill_s)
            end
        end
        prefill_s = median(getproperty.(full, :prefill_s))
        decode_s = median(getproperty.(full, :decode_s))
        push!(cases, (; prompt_tokens=n, decode_steps=steps, full, chunk32_prefill_s=chunk32,
            median_prefill_s=prefill_s, median_chunk32_prefill_s=isempty(chunk32) ? nothing : median(chunk32),
            median_decode_s=decode_s, prefill_tokens_s=n/prefill_s, decode_tokens_s=steps/decode_s))
    end
    write(output_path, JSON3.write((; backend="LifeAI.jl", expert_backend, julia=string(VERSION),
        cuda_jl=string(pkgversion(CUDA)), load_s, loaded_vram_mib=load_mib, cases)))
    return model
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) in (3, 4) || error("Usage: benchmark_inkling2_mini.jl MODEL_DIR FIXTURES_JSON OUTPUT_JSON [packed|bf16|reference]")
    run(ARGS[1:3]..., length(ARGS) == 4 ? Symbol(ARGS[4]) : :packed)
end
