#!/usr/bin/env julia
# CPU Qwen3-0.6B with a local checkpoint. No downloads.
# OPENBLAS_NUM_THREADS=1 julia -O0 --project=. benchmarks/qwen3_continuation_decisions.jl MODEL_DIR
using LifeAI
using LinearAlgebra: BLAS
using Statistics: median

function cache_size(prompt)
    cache = first(prompt.root)
    bytes = sum(sizeof(layer.keys) + sizeof(layer.values) for layer in cache.layers)
    return (; slots=cache.max_seq_len, bytes)
end

function check_static_reservation(bundle, text, labels, prompt, scores)
    window = bundle.model.max_seq_len
    wide = prepare_hf_scoring(bundle, text; cache=:static,
        max_candidate_tokens=window - length(prompt.prompt_ids) + 1)
    @assert score_hf_continuations(wide, labels) == scores
    reserved, whole = cache_size(prompt), cache_size(wide)
    @assert reserved.slots == length(prompt.prompt_ids) + prompt.max_candidate_tokens - 1
    @assert whole.slots == window
    @assert reserved.bytes * whole.slots == whole.bytes * reserved.slots
    println((; reserved, whole, same_scores=true))
    flush(stdout)
end

function benchmark_continuation_decisions(bundle; repeats=3)
    chat(question) = apply_qwen3_chat_template(bundle.tokenizer,
        [(role="user", content=question)]; enable_thinking=false)
    prepare(text) = prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=2)
    text = chat("法国的首都是哪座城市？只输出城市名并加句号。")
    labels = ["北京。", "东京。", "伦敦。", "纽约。", "柏林。", "罗马。", "上海。", "巴黎。", "巴黎。"]
    prompt = prepare(text)
    scores = score_hf_continuations(prompt, labels)
    @assert all(r -> length(r.token_ids) == 2, scores.results)
    println((; julia=VERSION, cpu=Sys.CPU_NAME, blas_threads=BLAS.get_num_threads(),
        repeats, prompt_tokens=length(prompt.prompt_ids), candidates=length(labels)))
    flush(stdout)
    check_static_reservation(bundle, text, labels, prompt, scores)
    GC.gc()

    exhaustive() = continuation_consensus([score_hf_continuations(prompt, labels)])
    decide() = decide_hf_continuation(prompt, labels)
    reference, choice = exhaustive(), decide()
    order = sortperm([r.logprob for r in scores.results]; rev=true)
    distinct = unique(i -> scores.results[i].token_ids, order)
    @assert choice.indices == distinct[1:2]
    @assert choice.results == scores.results[choice.indices]
    @assert choice.best_index === reference.best_index && choice.reason === reference.reason
    @assert choice.margin == only(reference.margins)
    @assert choice.decode_steps <= scores.decode_steps
    strict = decide_hf_continuation(prompt, labels; min_margin=nextfloat(choice.margin))
    @assert isnothing(strict.best_index)
    @assert strict.reason === (iszero(choice.margin) ? :tie : :low_margin)
    println((; top_two=order[1:2], choice.indices, answers=labels[choice.indices],
        choice.margin, choice.reason, strict=strict.reason,
        full_steps=scores.decode_steps, decision_steps=choice.decode_steps))
    flush(stdout)

    function measure(f, expected)
        trial = @timed f()
        @assert trial.value == expected
        return (; trial.time, trial.bytes)
    end
    GC.gc()
    trials = map(1:repeats) do i
        if isodd(i)
            (measure(exhaustive, reference), measure(decide, choice))
        else
            selected = measure(decide, choice)
            (measure(exhaustive, reference), selected)
        end
    end
    summary(ts) = (; median_sec=median(t.time for t in ts),
                   median_bytes=Int(median(t.bytes for t in ts)))
    println((; exhaustive=summary(first.(trials)), decision=summary(last.(trials))))
    flush(stdout)

    orders = ("北京、东京还是巴黎", "东京、巴黎还是北京", "巴黎、北京还是东京")
    prompts = map(order -> prepare(chat("法国的首都是$(order)？只输出城市名并加句号。")), orders)
    options = ["北京。", "东京。", "巴黎。", "巴黎。"]
    full = map(p -> score_hf_continuations(p, options), prompts)
    baseline = continuation_consensus(full)
    group = decide_hf_continuation(prompts, options)
    @assert group.reason === baseline.reason && group.best_index === baseline.best_index
    @assert group.winners == baseline.winners && group.margins == baseline.margins
    full_steps = sum(r -> r.decode_steps, full)
    @assert group.decode_steps <= full_steps
    println((; group.winners, group.margins, group.reason, full_steps,
        decision_steps=group.decode_steps))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. benchmarks/qwen3_continuation_decisions.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=4096)
    benchmark_continuation_decisions(bundle)
end
