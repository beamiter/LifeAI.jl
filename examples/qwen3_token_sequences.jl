#!/usr/bin/env julia
# Choose one complete JSON response, even when city names span several IDs.
using LifeAI
using JSON3

function check_label_steps(result, paths)
    prefix = Int[]
    max_error = 0.0
    for step in result.trace
        # A deliberately simple reference. Rescan every label from scratch.
        depth = length(prefix) + 1
        ids = sort!(unique([path[depth] for path in paths if path[1:depth-1] == prefix]))
        scores = Float64.(step.logits[ids])
        if result.strategy === :greedy
            step.token_id == ids[argmax(scores)] || error("greedy branch mismatch")
        else
            step.distribution.token_ids == ids || error("invalid candidate IDs")
            weights = exp.(scores .- maximum(scores))
            probs = weights ./ sum(weights)
            index = something(findfirst(>(step.sample_uniform), cumsum(probs)), length(ids))
            step.token_id == ids[index] || error("draw mismatch")
            max_error = max(max_error, maximum(abs.(probs .- step.distribution.probabilities)))
        end
        push!(prefix, step.token_id)
    end
    prefix in paths && result.stop_reason === :sequence || error("incomplete label")
    max_error < 2e-6 || error("branch probability mismatch")
    return max_error
end

function token_sequences_demo(dir)
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(dir; variant=spec.variant, revision=spec.revision,
                                  max_seq_len=128)
    messages = [(role="user", content="法国的首都是北京、东京还是巴黎？只输出含 city 字段的 JSON 对象。")]
    prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
    labels = [JSON3.write((; city)) for city in ("北京", "东京", "巴黎")]
    paths = [LifeAI.encode(bundle.tokenizer, text; add_special_tokens=false) for text in labels]
    limit = maximum(length, paths) + 2
    options = (; max_new_tokens=limit, allowed_token_sequences=paths, capture_logits=true)
    greedy = generate_hf_text(bundle, prompt; options..., strategy=:greedy, cache=:dynamic)
    sample = generate_hf_text(bundle, prompt; options..., strategy=:sample, cache=:static,
        temperature=1, top_k=length(paths), top_p=1, sample_uniforms=fill(0.5, limit),
        capture_distribution=true)
    for result in (greedy, sample)
        max_error = check_label_steps(result, paths)
        result.completion in labels || error("unexpected JSON response")
        println((; result.strategy, city=JSON3.read(result.completion).city, result.generated_ids,
                 result.stop_reason, max_error))
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. examples/qwen3_token_sequences.jl MODEL_DIR")
    token_sequences_demo(only(ARGS))
end
