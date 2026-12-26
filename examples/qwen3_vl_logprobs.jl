#!/usr/bin/env julia
# Compare compact raw model log probabilities with a full-logit replay.
include("qwen3_vl_mixed_batch.jl")

function check_model_logprobs(row, baseline, n)
    row.generated_ids == baseline.generated_ids || error("scoring changed token IDs")
    row.completion == baseline.completion && row.stop_reason == baseline.stop_reason ||
        error("scoring changed the completion or stopping condition")
    length(row.trace) == length(baseline.trace) == length(row.generated_ids) ||
        error("missing trace steps")
    max_error = 0.0
    for (step, ref) in zip(row.trace, baseline.trace)
        step.logits === nothing || error("compact trace retained logits")
        step.token_id == ref.token_id || error("trace token differs at step $(step.step)")
        if row.strategy === :sample
            step.sampled_probability == ref.sampled_probability || error("sampling changed")
        end
        # Independent reference for the real checkpoint. Materialize the full
        # softmax and sort the entire vocabulary, including excluded candidates.
        weights = exp.(Float64.(ref.logits) .- maximum(ref.logits))
        probs = weights ./ sum(weights)
        ranked = sortperm(ref.logits; rev=true)[1:n]
        [x.token_id for x in step.top_logprobs] == ranked || error("candidate rank mismatch")
        max_error = max(max_error, abs(step.model_logprob - log(probs[step.token_id])))
        for x in step.top_logprobs
            x.hf_token_id == x.token_id - 1 || error("invalid Hugging Face ID")
            max_error = max(max_error, abs(x.logprob - log(probs[x.token_id])))
        end
    end
    max_error <= 1e-12 || error("model log probability mismatch ($max_error)")
    return max_error
end

function logprobs_demo(args)
    length(args) == 1 || error("usage: julia --project=. examples/qwen3_vl_logprobs.jl MODEL_DIR")
    (; inputs, options, questions, report) = qwen3_vl_mixed_inputs(abspath(only(args)))
    vision, decoder, tokenizer, chats = inputs
    columns = [1, 2, 2]
    policy = options.sampling_by_request[2]
    penalized = (; policy..., repetition_penalty=1.2f0, repetition_window=16, penalize_prompt=false)
    n = 3
    run(; kw...) = generate_hf_qwen3_vl_batch(vision, decoder, tokenizer, chats[columns];
        processor_spec=options.processor_spec, max_new_tokens=[1, 24, 24],
        stop_token_ids_by_request=options.stop_token_ids_by_request[columns],
        sampling_by_request=[nothing, policy, penalized],
        sample_uniforms=options.sample_uniforms[:, columns], kw...)
    @info "Generating a full-logit reference"
    baseline = run(; cache=:static, capture_logits=true, capture_distribution=true)
    @info "Replaying with compact scores"
    replay = run(; cache=baseline.cache, top_logprobs=n)
    replay.cache === baseline.cache || error("static cache was replaced")
    # Compare the policies only while both columns share the same prefix.
    control, adjusted = replay.results[2:3]
    changed = findfirst(i -> control.generated_ids[i] != adjusted.generated_ids[i],
        1:min(length(control.trace), length(adjusted.trace)))
    rows = map(questions[columns], replay.results, baseline.results) do question, row, ref
        max_error = check_model_logprobs(row, ref, n)
        step = row.strategy === :sample ? something(changed, 1) : 1
        candidates = [(; x..., piece=decode(tokenizer, [x.token_id]; errors=:replace),
            kept=row.strategy === :sample ? x.token_id in ref.trace[step].distribution.token_ids : nothing)
            for x in row.trace[step].top_logprobs]
        model_logprobs = [s.model_logprob for s in row.trace]
        sampled_probabilities = row.strategy === :sample ?
            [s.sampled_probability for s in row.trace] : nothing
        (; question, row.strategy, row.completion, row.generated_ids, row.stop_reason,
            repetition_penalty=get(first(row.trace), :repetition_penalty, 1f0),
            model_logprobs, sampled_probabilities, step, candidates, max_error)
    end
    JSON3.pretty(stdout, (; report.model_id, report.hf_revision, julia=string(VERSION),
        device="cpu", dtype="Float32", replay.prompt_lengths, token_id_base=1,
        top_logprobs=n, cache_reused=true, replay_ids_equal=true, first_difference=changed, rows))
    println()
end

abspath(PROGRAM_FILE) == abspath(@__FILE__) && logprobs_demo(ARGS)
