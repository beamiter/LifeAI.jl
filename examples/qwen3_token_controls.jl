#!/usr/bin/env julia
# A one-token, three-choice answer with independent probability checks.
using LifeAI

function token_controls_demo(dir)
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(dir; variant=spec.variant, revision=spec.revision,
                                max_seq_len=128)
    messages = [(role="user", content="哪一个是行星？ A. 月球 B. 火星 C. 太阳。只输出 A、B 或 C。")]
    prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
    ids = sort([only(LifeAI.encode(bundle.tokenizer, label; add_special_tokens=false))
                for label in ("A", "B", "C")])
    # Reversed order and a duplicate must not change the probability mass.
    options = (; cache=:static, max_new_tokens=1, allowed_token_ids=[reverse(ids); ids[1]],
               capture_logits=true, top_logprobs=3)
    greedy = generate_hf_text(bundle, prompt; options..., strategy=:greedy)
    raw = only(greedy.trace).logits
    order = sortperm(raw[ids]; rev=true)
    only(greedy.generated_ids) == ids[first(order)] || error("greedy choice mismatch")

    # Promote the runner-up by two logit units, then freeze a draw.
    bias = Dict(ids[order[2]] => 2f0)
    sampled = generate_hf_text(bundle, prompt; options..., strategy=:sample,
        logit_bias=bias, temperature=1f0, top_k=3, top_p=1f0, sample_uniforms=[0.5],
        capture_distribution=true)
    step = only(sampled.trace)
    raw == step.logits || error("raw logits changed")
    step.distribution.token_ids == ids || error("candidate IDs changed")
    scores = Float64[raw[id] + get(bias, id, 0f0) for id in ids]
    weights = exp.(scores .- maximum(scores))
    probabilities = weights ./ sum(weights)
    selected = findfirst(>(step.sample_uniform), cumsum(probabilities))
    step.token_id == ids[selected] || error("sample mismatch")
    err = maximum(abs.(probabilities .- step.distribution.probabilities))
    err < 2e-6 || error("candidate probability mismatch")
    step.sampled_probability == step.distribution.probabilities[selected] ||
        error("selected probability mismatch")
    centered = Float64.(raw) .- maximum(raw)
    logprob = centered[step.token_id] - log(sum(exp, centered))
    isapprox(logprob, step.model_logprob; atol=1e-10) || error("raw log probability mismatch")
    println((; greedy=greedy.completion, sampled=sampled.completion, ids, bias,
             probabilities, max_error=err, model_logprob=step.model_logprob))
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. examples/qwen3_token_controls.jl MODEL_DIR")
    token_controls_demo(only(ARGS))
end
