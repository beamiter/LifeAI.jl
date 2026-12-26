#!/usr/bin/env julia
# CPU, real Qwen3-0.6B. Include preparation in every timed series.
using LifeAI
using LinearAlgebra: BLAS
using Statistics: median

function benchmark_reusable_scoring(bundle; repeats=3, cache=:static)
    messages = [(role="user", content="法国的首都是哪座城市？只输出城市名。")]
    prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
    choices = (["北京", "东京", "巴黎"], ["伦敦", "巴黎", "柏林"],
               ["罗马", "上海", "巴黎", "纽约", "巴黎"])
    ids(label) = LifeAI.encode(bundle.tokenizer, label; add_special_tokens=false)
    @assert all(length(ids(label)) == 1 for group in choices for label in group)
    independent() = map(group -> score_hf_continuations(bundle, prompt, group; cache), choices)
    function together()
        prepared = prepare_hf_scoring(bundle, prompt; cache, max_candidate_tokens=1)
        return map(group -> score_hf_continuations(prepared, group), choices)
    end
    reference = independent()
    @assert reference == together()
    @assert all(result.decode_steps == 0 for result in reference)
    println((; julia=VERSION, cpu=Sys.CPU_NAME, blas_threads=BLAS.get_num_threads(),
        cache, repeats, prompt_tokens=length(first(reference).prompt_ids),
        best=map((group, r) -> group[r.best_index], choices, reference),
        independent_prefills=length(choices), reused_prefills=1))
    flush(stdout)

    function measure(f)
        trial = @timed f()
        @assert trial.value == reference
        return (; trial.time, trial.bytes)
    end
    GC.gc()
    trials = map(1:repeats) do i
        if isodd(i)
            (measure(independent), measure(together))
        else
            reused = measure(together)
            (measure(independent), reused)
        end
    end
    summary(ts) = (; median_sec=median(t.time for t in ts),
                   median_bytes=Int(median(t.bytes for t in ts)))
    println((; independent=summary(first.(trials)), reused=summary(last.(trials))))
    flush(stdout)

    # Reuse after traversing two different branches, then repeat the first
    # single-token query. The root and its normalization must not change.
    prepared = prepare_hf_scoring(bundle, prompt; cache, max_candidate_tokens=2)
    longer = ["北京。", "巴黎。", "巴黎！", "巴黎。"]
    @assert all(length(ids(label)) == 2 for label in longer)
    multi = score_hf_continuations(prepared, longer; ranking=:mean)
    @assert multi == score_hf_continuations(bundle, prompt, longer; cache, ranking=:mean)
    @assert multi.decode_steps == 2
    @assert score_hf_continuations(prepared, first(choices)) == first(reference)
    println((; multi.decode_steps, multi.best_index, root_unchanged=true))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. benchmarks/qwen3_reusable_scoring.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                   max_seq_len=256)
    benchmark_reusable_scoring(bundle)
end
