#!/usr/bin/env julia
# Compare full and last-position vocabulary projection on a real CPU model.
using LifeAI
using Statistics: median
using LinearAlgebra: BLAS

function timed_prefill(bundle, prompt, make_cache, keep)
    cache = make_cache(bundle.model)
    trial = @timed prefill(bundle.model, bundle.parameters, bundle.states, prompt, cache;
                           logits_to_keep=keep)
    logits, kv, state = trial.value
    return (; logits, kv, state, trial.time, trial.bytes)
end

function verify_prefill_tail(bundle, prompt, full, tail)
    n = length(prompt)
    @assert size(full.logits) == (bundle.model.vocab_size, n, 1)
    @assert size(tail.logits) == (bundle.model.vocab_size, 1, 1)
    @assert full.kv.position == tail.kv.position == n
    for (a, b) in zip(full.kv.layers, tail.kv.layers)
        for field in (:keys, :values)
            @assert view(getproperty(a, field), :, :, 1:n, :) ==
                    view(getproperty(b, field), :, :, 1:n, :)
        end
    end
    reference = view(full.logits, :, n, 1)
    last = vec(tail.logits)
    err = maximum(abs.(last .- reference))
    @assert err < 5f-4
    id = argmax(reference)
    @assert id == argmax(last)
    next(step) = first(decode_step(bundle.model, bundle.parameters, step.state, id, step.kv))
    @assert next(full) == next(tail)
    return (; max_error=err, next_id=id, full_output_bytes=sizeof(full.logits),
            tail_output_bytes=sizeof(tail.logits))
end

function benchmark_prefill_tail(bundle; repeats=3, prompt_length=96)
    @assert 0 < prompt_length < bundle.model.max_seq_len && repeats > 0
    text = repeat("法国的首都是北京、东京还是巴黎？请给出一个简短的答案。", prompt_length)
    prompt = LifeAI.encode(bundle.tokenizer, text; add_special_tokens=false)[1:prompt_length]
    println((; julia=VERSION, cpu=Sys.CPU_NAME, threads=BLAS.get_num_threads(),
             prompt_length, vocab=bundle.model.vocab_size, repeats))
    for (cache, init) in ((:dynamic, init_kv_cache), (:static, init_static_kv_cache))
        run(keep) = timed_prefill(bundle, prompt, init, keep)
        check = verify_prefill_tail(bundle, prompt, run(0), run(1))
        println((; cache, check...))
        flush(stdout)
        GC.gc()
        function measure(keep)
            trial = run(keep)
            return (; trial.time, trial.bytes)
        end
        # Alternate the order after warming both paths. Exclude cache allocation,
        # tokenization, the output checks and the subsequent decode.
        trials = map(1:repeats) do i
            if isodd(i)
                (measure(0), measure(1))
            else
                tail = measure(1)
                (measure(0), tail)
            end
        end
        summarize(ts) = (; median_sec=median(t.time for t in ts),
                          median_bytes=Int(median(t.bytes for t in ts)))
        println((; cache, full=summarize(first.(trials)), tail=summarize(last.(trials))))
        flush(stdout)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. benchmarks/qwen3_prefill_tail.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=128)
    benchmark_prefill_tail(bundle)
end
