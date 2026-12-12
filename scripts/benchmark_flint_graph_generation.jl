#!/usr/bin/env julia
# Compare end-to-end batch-one generation on the same resident device-routed
# model. The timer includes prefill, graph setup, sampling and callbacks.
using Random, Statistics
include("verify_flint_compact.jl")

function flint_generation_trial(bundle, prompt, count, graph, temperature)
    timestamps = UInt64[]
    sampled = Int[]
    sizehint!(timestamps,count)
    sizehint!(sampled,count)
    callback = function(token)
        push!(timestamps,time_ns())
        push!(sampled,token)
        nothing
    end
    rng = Xoshiro(2026121302)
    GC.gc(true)
    CUDA.synchronize()
    started = time_ns()
    ids = generate_flint_tokens(bundle,prompt; max_new_tokens=count,temperature,
        cuda_graph=graph,rng,eos_ids=Int[],on_token=callback)
    CUDA.synchronize()
    finished = time_ns()
    length(ids) == count && sampled == ids || error("callback count or token order mismatch")
    all(isfinite, timestamps) && issorted(timestamps) || error("non-monotonic token timestamps")
    first_token = (timestamps[1] - started)/1e9
    total = (finished-started)/1e9
    first_decode = (timestamps[2]-timestamps[1])/1e9
    decode = (timestamps[end]-timestamps[1])/1e9
    return ids, (; total_s=total, first_token_s=first_token, first_decode_s=first_decode,
        decode_s=decode, replay_s=decode-first_decode, tokens_per_second=(count-1)/decode)
end

function flint_graph_generation(model_dir, root)
    BLAS.set_num_threads(2)
    worker = FlintHTTPWorker.Worker(; cuda_graph=true)
    FlintHTTPWorker.load_worker!(worker; model_dir, dtype=BFloat16, activation_scaling=:token,
        portable_device=:reconstruct, device_routing=true, warmup=true)
    worker.ready || error("graph worker failed to load: $(worker.load_error)")
    native = worker.bundle
    prompt = encode(worker.tokenizer,apply_flint_chat_template(worker.tokenizer,
        [(role="user",content="请用中文写一篇关于四季变化的科普文章，说明地轴倾角的作用，并解释南北半球的差别。")]))
    revision = String(JSON3.read(read(joinpath(model_dir,".verified-download.json"))).revision)
    report = Dict{String,Any}("schema"=>"flint-graph-generation-v1","complete"=>false,
        "revision"=>revision,"julia"=>string(VERSION),"cuda_jl"=>string(pkgversion(CUDA)),
        "device"=>CUDA.name(CUDA.device()),"prompt_ids"=>prompt .- 1,
        "prompt_tokens"=>length(prompt),"cases"=>Any[],
        "method"=>"Fixed length, EOS ignored. One resident compact model, BF16 norms, device routing, token activation scaling. Fresh caches, one warmup per mode and length, alternating order. Timings include setup, sampling and callbacks.")
    persist() = save_report(joinpath(root,"generation.json"),report)
    mkdir(root)
    for (i,(count,temperature,repeats)) in enumerate(((32,0f0,6),(256,0f0,6),(1024,0f0,4),(128,0.7f0,2)))
        trials = Dict("eager"=>Any[],"graph"=>Any[])
        reference = Int[]
        for repeat in 0:repeats
            order = iseven(i+repeat) ? (false,true) : (true,false)
            for (position,graph) in enumerate(order)
                mode = graph ? "graph" : "eager"
                ids,trial = flint_generation_trial(native,prompt,count,graph,temperature)
                if isempty(reference)
                    append!(reference,ids)
                else
                    ids == reference || error("token drift at $count tokens, $temperature, $mode, $repeat")
                end
                println(count," ",temperature," ",repeat," ",mode," ",JSON3.write(trial)); flush(stdout)
                repeat == 0 && continue
                push!(trials[mode],merge(trial,(; position)))
            end
        end
        digest = bytes2hex(sha256(JSON3.write(reference .- 1)))
        summary = Dict{String,Any}()
        for (mode,samples) in trials
            summary[mode] = (; median_total_ms=1000*median(x.total_s for x in samples),
                first_token_ms=1000*median(x.first_token_s for x in samples),
                first_decode_ms=1000*median(x.first_decode_s for x in samples),
                tokens_per_second=(count-1)/median(x.decode_s for x in samples),
                after_first_decode_tokens_per_second=(count-2)/median(x.replay_s for x in samples))
        end
        wins = sum(a.total_s>b.total_s for (a,b) in zip(trials["eager"],trials["graph"]))
        push!(report["cases"],(; count,temperature,repeats,trials,summary,
            faster_total_pairs=wins,token_ids_sha256=digest))
        persist()
    end
    eager = FlintHTTPWorker.Worker()
    eager.bundle,eager.tokenizer,eager.ready,eager.phase = worker.bundle,worker.tokenizer,true,"ready"
    eager_http = check_flint_compact_http(eager)
    graph_http = check_flint_compact_http(worker)
    for (a,b) in zip(eager_http,graph_http)
        a.text_sha256 == b.text_sha256 && a.eval_count == b.eval_count &&
            a.native_calls == b.native_calls && a.grouped_calls == b.grouped_calls ||
            error("eager and graph worker responses differ")
    end
    report["http"] = (; eager=eager_http,graph=graph_http)
    report["complete"] = true
    persist()
    println("Full generation and loopback checks passed")
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 2 || error("Usage: benchmark_flint_graph_generation.jl MODEL_DIR OUTPUT_DIR")
    flint_graph_generation(ARGS...)
end
