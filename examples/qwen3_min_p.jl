#!/usr/bin/env julia
# Verify min-p on CPU with local Qwen3-0.6B weights and fixed draws.
using LifeAI
using Random: Xoshiro

# Independent full ranking and Float64 probability reference for this
# example's unpenalized scores. Check the draw in vocabulary order.
function check_min_p(step)
    scores = step.logits ./ step.temperature
    ids = sortperm(scores; lt=(>))[1:step.top_k]
    weights = exp.(Float64.(scores[ids]) .- maximum(scores))
    nucleus = something(findfirst(>=(step.top_p), cumsum(weights ./ sum(weights))), length(ids))
    resize!(ids, nucleus)
    resize!(weights, nucleus)
    keep = weights .>= get(step, :min_p, 0f0) * maximum(weights)
    ids, weights = ids[keep], weights[keep]
    order = sortperm(ids)
    ids = ids[order]
    probs = weights[order] ./ sum(weights)
    ids == step.distribution.token_ids || error("candidate mismatch at step $(step.step)")
    chosen = something(findfirst(>(step.sample_uniform), cumsum(probs)), length(ids))
    ids[chosen] == step.token_id || error("draw mismatch at step $(step.step)")
    err = maximum(abs.(probs .- step.distribution.probabilities))
    err < 2e-6 || error("probability mismatch at step $(step.step)")
    return (; removed=nucleus - length(ids), err)
end

function min_p_demo(dir)
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(dir; variant=spec.variant, revision=spec.revision,
                                max_seq_len=128)
    messages = [(role="user", content="请用一句话描述春天的西湖。")]
    prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
    draws = rand(Xoshiro(195), 24)
    for min_p in (nothing, 0.1f0)
        answer = generate_hf_text(bundle, prompt; cache=:static, strategy=:sample,
            temperature=0.8f0, top_k=40, top_p=0.95f0, min_p,
            max_new_tokens=length(draws), sample_uniforms=draws,
            capture_logits=true, capture_distribution=true)
        checks = map(check_min_p, answer.trace)
        println((; min_p, completion=answer.completion, steps=length(checks),
            removed=sum(c -> c.removed, checks), max_error=maximum(c -> c.err, checks)))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. examples/qwen3_min_p.jl MODEL_DIR")
    min_p_demo(only(ARGS))
end
