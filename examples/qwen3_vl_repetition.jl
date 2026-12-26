#!/usr/bin/env julia
# Use the same image, question and random draws for both columns. Only the
# second column's repetition penalty changes on replay.
include("qwen3_vl_mixed_batch.jl")

function check_repetition_scores(row)
    changed_steps = Int[]
    for t in row.trace
        history = row.generated_ids[max(1, t.step - t.repetition_window):t.step-1]
        prior = unique(history)
        length(prior) == t.penalized_count || error("unexpected history at step $(t.step)")
        adjusted = copy(t.logits)
        for id in prior
            x = adjusted[id]
            adjusted[id] = x < 0 ? x * t.repetition_penalty : x / t.repetition_penalty
        end
        maximum(adjusted) == t.top_logit || error("incorrect top score at step $(t.step)")
        kept = t.distribution.token_ids
        adjusted[kept] ./ t.temperature == t.distribution.logits ||
            error("incorrect filtered scores at step $(t.step)")
        any(id -> id in prior && adjusted[id] != t.logits[id], kept) &&
            push!(changed_steps, t.step)
    end
    return changed_steps
end

function repetition_demo(args)
    length(args) == 1 || error("usage: julia --project=. examples/qwen3_vl_repetition.jl MODEL_DIR")
    (; inputs, options, questions, report) = qwen3_vl_mixed_inputs(abspath(only(args)))
    vision, decoder, tokenizer, chats = inputs
    repeated = [chats[2], chats[2]]
    sampling = options.sampling_by_request[2]
    penalty = (; repetition_penalty=1.2f0, repetition_window=16, penalize_prompt=false)
    common = (; options.processor_spec, max_new_tokens=maximum(options.max_new_tokens),
        sampling..., sample_uniforms=options.sample_uniforms[:, [2, 2]],
        capture_logits=true, capture_distribution=true)
    run(; kwargs...) = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, repeated;
        common..., kwargs...)

    baseline = run(; cache=:static)
    baseline.results[1].trace == baseline.results[2].trace || error("baseline columns differ")
    fragments = [String[], String[]]
    replay = run(; cache=baseline.cache, sampling_by_request=[nothing, penalty],
        on_text=(b, piece) -> push!(fragments[b], piece))
    replay.cache === baseline.cache || error("static cache was replaced")
    control, penalized = replay.results
    control.trace == baseline.results[1].trace || error("control column changed")
    control.trace[1].logits == penalized.trace[1].logits || error("initial logits differ")
    join.(fragments) == [r.completion for r in replay.results] || error("stream differs from result")
    changed_steps = check_repetition_scores(penalized)
    rows = [(; r.completion, r.generated_ids, r.stop_reason) for r in replay.results]
    JSON3.pretty(stdout, (; report.model_id, report.hf_revision, julia=string(VERSION),
        device="cpu", dtype="Float32", question=questions[2], penalty,
        control_trace_equal=true, filtered_scores_checked=length(penalized.trace),
        changed_steps, rows))
    println()
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && repetition_demo(ARGS)
