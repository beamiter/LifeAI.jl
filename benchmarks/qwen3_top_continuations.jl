#!/usr/bin/env julia
# CPU Qwen3-0.6B, no downloads. Run with a local checkpoint:
# OPENBLAS_NUM_THREADS=1 julia -O0 --project=. benchmarks/qwen3_top_continuations.jl MODEL_DIR
using LifeAI
using JSON3
using LinearAlgebra: BLAS
using Statistics: median

function benchmark_top_continuations(bundle; repeats=3, cache=:static)
    cities = ["北京", "东京", "伦敦", "纽约", "柏林", "罗马", "上海", "巴黎"]
    function prepare(question, answers)
        text = apply_qwen3_chat_template(bundle.tokenizer, [(role="user", content=question)];
                                          enable_thinking=false)
        paths = [LifeAI.encode(bundle.tokenizer, s; add_special_tokens=false) for s in answers]
        prompt = prepare_hf_scoring(bundle, text; cache, max_candidate_tokens=maximum(length, paths))
        return prompt, paths
    end
    labels = cities .* "。"
    prompt, paths = prepare("法国的首都是哪座城市？只输出城市名并加句号。", labels)
    @assert all(path -> length(path) == 2, paths)

    # Both methods receive the same prepared prompt and the same strings.
    # The exhaustive baseline already selects the maximum without sorting.
    exhaustive() = score_hf_continuations(prompt, labels)
    pruned() = top_hf_continuations(prompt, labels)
    full, top = exhaustive(), pruned()
    @assert top.indices == [full.best_index]
    @assert top.prompt_ids == full.prompt_ids
    @assert top.results == full.results[top.indices]
    @assert top.decode_steps <= full.decode_steps
    println((; julia=VERSION, cpu=Sys.CPU_NAME, blas_threads=BLAS.get_num_threads(),
        cache, repeats, prompt_tokens=length(full.prompt_ids), candidates=length(labels),
        winner=labels[full.best_index], full_steps=full.decode_steps, top_steps=top.decode_steps))
    flush(stdout)

    function measure(f, expected)
        trial = @timed f()
        @assert trial.value == expected
        return (; trial.time, trial.bytes)
    end
    GC.gc()
    trials = map(1:repeats) do i
        if isodd(i)
            (measure(exhaustive, full), measure(pruned, top))
        else
            selected = measure(pruned, top)
            (measure(exhaustive, full), selected)
        end
    end
    summary(ts) = (; median_sec=median(t.time for t in ts),
                   median_bytes=Int(median(t.bytes for t in ts)))
    println((; exhaustive=summary(first.(trials)), top=summary(last.(trials))))
    flush(stdout)

    # A common JSON prefix, a repeated label and a larger k exercise
    # the ranking logic when the first token cannot separate candidates.
    objects = [JSON3.write((; city)) for city in [cities; last(cities)]]
    structured, ids = prepare("法国的首都是哪座城市？只输出含 city 字段的 JSON 对象。", objects)
    scored = score_hf_continuations(structured, objects; ranking=:mean)
    indices = sortperm([row.mean_logprob for row in scored.results]; rev=true)[1:3]
    selected = top_hf_continuations(structured, ids; k=3, ranking=:mean)
    @assert selected.indices == indices
    @assert selected.results == scored.results[indices]
    @assert selected.decode_steps <= scored.decode_steps
    println((; ranking=:mean, indices, answers=objects[indices],
        full_steps=scored.decode_steps, top_steps=selected.decode_steps))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. benchmarks/qwen3_top_continuations.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                   max_seq_len=256)
    benchmark_top_continuations(bundle)
end
