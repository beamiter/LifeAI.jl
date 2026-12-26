#!/usr/bin/env julia
# Change the order in the question, keeping the candidate list fixed.
using LifeAI

function prompt_consensus_demo(bundle; min_margin=0.0)
    labels = ["北京。", "东京。", "巴黎。"]
    orders = ("北京、东京还是巴黎", "东京、巴黎还是北京", "巴黎、北京还是东京")
    reports = map(orders) do order
        messages = [(role="user", content="法国的首都是$(order)？只输出城市名并加句号。")]
        prompt = apply_qwen3_chat_template(bundle.tokenizer, messages; enable_thinking=false)
        result = score_hf_continuations(bundle, prompt, labels; cache=:static)
        println((; order, winner=labels[result.best_index], scores=[r.logprob for r in result.results]))
        result
    end
    decision = continuation_consensus(reports; min_margin)
    selected = isnothing(decision.best_index) ? nothing : labels[decision.best_index]
    println((; selected, decision.reason, decision.margins))
    return decision
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. examples/qwen3_prompt_consensus.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=128)
    prompt_consensus_demo(bundle)
end
