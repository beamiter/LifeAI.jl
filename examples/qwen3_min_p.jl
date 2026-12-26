#!/usr/bin/env julia
# Verify min-p on CPU with local Qwen3-0.6B weights and fixed draws.
using LifeAI
using Random: Xoshiro

# Recount the prompt and generated prefix independently, then use a full
# ranking and Float64 probabilities to check the draw in vocabulary order.
function check_min_p(step, prefix)
    scores = copy(step.logits)
    if hasproperty(step, :presence_penalty)
        history = last(prefix, step.repetition_window)
        for id in unique(history)
            scores[id] -= step.presence_penalty + step.frequency_penalty * count(==(id), history)
        end
        maximum(scores) == step.top_logit || error("adjusted score mismatch at step $(step.step)")
    end
    scores ./= step.temperature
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

function min_p_demo(dir; compare_penalties=false)
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(dir; variant=spec.variant, revision=spec.revision,
                                max_seq_len=128)
    messages = [(role="user", content="请用一句话描述春天的西湖。")]
    prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
    draws = rand(Xoshiro(195), 24)
    baseline = (; min_p=0.1f0)
    penalized = (; baseline..., presence_penalty=0.5f0, frequency_penalty=0.25f0,
                 repetition_window=32)
    settings = compare_penalties ? (baseline, penalized) : ((; min_p=nothing), baseline)
    for options in settings
        answer = generate_hf_text(bundle, prompt; cache=:static, strategy=:sample,
            temperature=0.8f0, top_k=40, top_p=0.95f0, options...,
            max_new_tokens=length(draws), sample_uniforms=draws,
            capture_logits=true, capture_distribution=true)
        prefix = copy(answer.prompt_ids)
        checks = map(answer.trace) do step
            check = check_min_p(step, prefix)
            push!(prefix, step.token_id)
            check
        end
        println((; options..., completion=answer.completion, steps=length(checks),
            removed=sum(c -> c.removed, checks), max_error=maximum(c -> c.err, checks)))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    compare_penalties = length(ARGS) == 2 && ARGS[2] == "--penalties"
    length(ARGS) == 1 || compare_penalties ||
        error("usage: julia --project=. examples/qwen3_min_p.jl MODEL_DIR [--penalties]")
    min_p_demo(first(ARGS); compare_penalties)
end
