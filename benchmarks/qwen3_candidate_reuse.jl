#!/usr/bin/env julia
# CPU, local weights only.
# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 benchmarks/qwen3_candidate_reuse.jl MODEL_DIR
using LifeAI
using LinearAlgebra: BLAS
using Statistics: median

# Keep the most recent output alive just as a caller consuming the result would.
const _reuse_output = Ref{Any}(nothing)

function _reuse_trial(f)
    trial = @timed f()
    _reuse_output[] = trial.value
    return (; trial.time, trial.bytes)
end

function _reuse_summary(trials)
    return (; median_us=round(median(t.time for t in trials) * 1e6; digits=2),
        bytes=Int(median(t.bytes for t in trials)))
end

function _reuse_pairs(f, raw, prepared, repeats)
    baseline() = f(raw)
    reused() = f(prepared)
    @assert baseline() == reused()
    _reuse_trial(baseline)
    _reuse_trial(reused)
    GC.gc()
    trials = map(1:repeats) do i
        if isodd(i)
            (_reuse_trial(baseline), _reuse_trial(reused))
        else
            second = _reuse_trial(reused)
            (_reuse_trial(baseline), second)
        end
    end
    return (; raw=_reuse_summary(first.(trials)), saved=_reuse_summary(last.(trials)))
end

function benchmark_candidate_reuse(bundle; repeats=31)
    chat(question) = apply_qwen3_chat_template(bundle.tokenizer,
        [(role="user", content=question)]; enable_thinking=false)
    # Single-token codes isolate candidate handling from decoder latency.
    labels = [string.(collect('0':'9')); string.(collect('A':'Z')); string.(collect('a':'z')); "5"]
    prepare() = prepare_hf_candidates(bundle, labels)
    plan = prepare()
    @assert length(plan) == 63 && plan.longest == 1 && plan[6] == plan[end]
    _reuse_trial(prepare)
    GC.gc()
    setup = _reuse_summary([_reuse_trial(prepare) for _ in 1:repeats])
    println((; julia=VERSION, cpu=Sys.CPU_NAME, blas_threads=BLAS.get_num_threads(),
        repeats, candidates=length(plan), setup))
    flush(stdout)
    questions = ["2+3 等于几？只输出一个数字。", "3+2 等于几？只输出一个数字。"]
    prompts = [prepare_hf_scoring(bundle, chat(s); cache=:static,
        max_candidate_tokens=plan.longest) for s in questions]
    full(p) = score_hf_continuations(first(prompts), p)
    top(p) = top_hf_continuations(first(prompts), p; k=5)
    decide(p) = decide_hf_continuation(prompts, p)
    for (name, f) in ((:full, full), (:top5, top), (:two_prompts, decide))
        times = _reuse_pairs(f, labels, plan, repeats)
        @assert f(plan).decode_steps == 0
        println((; operation=name, times...))
        flush(stdout)
    end
    group = decide(plan)
    println((; group.winners, answers=labels[group.winners], group.reason, group.margins))
    flush(stdout)

    # Reuse a multi-token answer set across scoring and constrained generation.
    cities = ["北京。", "东京。", "巴黎。", "巴黎。"]
    options = prepare_hf_candidates(bundle, cities)
    text = chat("法国的首都是哪座城市？只输出城市名并加句号。")
    prompt = prepare_hf_scoring(bundle, text; cache=:static, max_candidate_tokens=options.longest)
    @assert options.longest == 2
    scored = score_hf_continuations(prompt, options)
    @assert scored == score_hf_continuations(prompt, cities)
    choice = decide_hf_continuation(prompt, options)
    @assert choice == decide_hf_continuation(prompt, cities)
    @assert choice.margin == only(continuation_consensus([scored]).margins)
    constrained(paths) = generate_hf_text(bundle, text; cache=:static, strategy=:greedy,
        allowed_token_sequences=paths, max_new_tokens=options.longest, top_logprobs=3)
    paths = [LifeAI.encode(bundle.tokenizer, label; add_special_tokens=false) for label in cities]
    @assert paths == collect(options)
    baseline, first_use, reused = constrained(paths), constrained(options), constrained(options)
    for run in (first_use, reused)
        @assert run.generated_ids == baseline.generated_ids && run.generated_ids in paths
        @assert run.trace == baseline.trace
        @assert run.completion == baseline.completion && run.stop_reason === :sequence
    end
    println((; choice.indices, answers=cities[choice.indices], choice.margin,
        choice.reason, generated=reused.completion, reused.stop_reason, same_trace=true))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. benchmarks/qwen3_candidate_reuse.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=256)
    benchmark_candidate_reuse(bundle)
end
