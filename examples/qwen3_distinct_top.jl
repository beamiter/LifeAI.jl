# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_distinct_top.jl MODEL_DIR
using LifeAI

function distinct_top_demo(bundle)
    labels = ["北京。", "东京。", "巴黎。", "巴黎。"]
    answers = prepare_hf_candidates(bundle, labels)
    messages = [(role="user", content="法国的首都是哪座城市？只输出城市名并加句号。")]
    text = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
    for cache in (:dynamic, :static)
        prompt = prepare_hf_scoring(bundle, text; cache, max_candidate_tokens=answers.longest)
        for ranking in (:sum, :mean)
            top = top_hf_continuations(prompt, answers; k=2, ranking)
            different = top_hf_continuations(prompt, answers; k=2, ranking, distinct=true)
            # Independently rank all rows before keeping first occurrences.
            full = score_hf_continuations(prompt, labels; ranking)
            field = ranking === :sum ? :logprob : :mean_logprob
            order = sortperm(full.results; by=row -> getproperty(row, field), rev=true)
            expected = unique(i -> full.results[i].token_ids, order)[1:2]
            @assert top.indices == order[1:2]
            @assert different.indices == expected
            @assert different.results == full.results[expected]
            @assert different.decode_steps <= full.decode_steps
            decision = decide_hf_continuation(prompt, answers; ranking)
            @assert decision.indices == expected && decision.results == different.results
            println((; cache, ranking, default_indices=top.indices, distinct_indices=different.indices,
                     answers=labels[different.indices], different.decode_steps, full_steps=full.decode_steps,
                     decision.margin))
        end
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. examples/qwen3_distinct_top.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=256)
    distinct_top_demo(bundle)
end
