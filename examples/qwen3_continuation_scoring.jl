#!/usr/bin/env julia
# Rank the same complete JSON answers used in qwen3_token_sequences.jl.
using LifeAI
using JSON3

# Score each candidate independently with a full uncached forward pass.
function full_continuation_scores(bundle, prompt_ids, ids)
    input = reshape([prompt_ids; ids[1:end-1]], :, 1)
    logits, _ = bundle.model(input, bundle.parameters, bundle.states)
    return map(eachindex(ids)) do i
        scores = Float64.(logits[:, length(prompt_ids) + i - 1, 1])
        centered = scores .- maximum(scores)
        return centered[ids[i]] - log(sum(exp, centered))
    end
end

function continuation_scoring_demo(dir)
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(dir; variant=spec.variant, revision=spec.revision,
                                  max_seq_len=128)
    return recheck_scores(bundle)
end

function recheck_scores(bundle)
    messages = [(role="user", content="法国的首都是北京、东京还是巴黎？只输出含 city 字段的 JSON 对象。")]
    prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
    labels = [JSON3.write((; city)) for city in ("北京", "东京", "巴黎")]
    ids(text) = LifeAI.encode(bundle.tokenizer, text; add_special_tokens=false)
    prompt_ids, paths = ids(prompt), ids.(labels)
    reference = [full_continuation_scores(bundle, prompt_ids, path) for path in paths]
    prefixes = Set(Tuple(p[1:i]) for p in paths for i in 1:length(p)-1)
    independent_steps = sum(length(p) - 1 for p in paths)
    for cache in (:dynamic, :static)
        scores = score_hf_continuations(bundle, prompt, labels; cache)
        scores.prompt_ids == prompt_ids || error("prompt IDs changed")
        scores.decode_steps == length(prefixes) || error("prefix reuse mismatch")
        scores.best_index == argmax(sum.(reference)) || error("ranking mismatch")
        max_error = 0.0
        for (i, row) in enumerate(scores.results)
            row.token_ids == paths[i] || error("candidate IDs changed")
            max_error = max(max_error, maximum(abs.(row.token_logprobs .- reference[i])))
        end
        max_error < 5e-4 || error("uncached log probability mismatch")
        println((; cache, best=labels[scores.best_index],
            logprobs=[r.logprob for r in scores.results],
            scores.decode_steps, independent_steps, max_error))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. examples/qwen3_continuation_scoring.jl MODEL_DIR")
    continuation_scoring_demo(only(ARGS))
end
