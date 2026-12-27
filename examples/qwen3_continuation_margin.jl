# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_margin.jl MODEL_DIR
include("qwen3_continuation_calibration.jl")

function margin_demo(bundle, data=mmlu_three_groups(bundle))
    (; groups, reports, targets) = data
    train = groups .== 0
    held = reports[.!train]
    # Prepare two held-out prompts to check the exact top-two path. Reuse
    # each prompt at both thresholds without repeating prefill.
    labels = prepare_hf_candidates(bundle, [" A", " B", " C", " D"])
    prompts = [prepare_hf_scoring(bundle, r.prompt_ids; cache=:static,
                                  max_candidate_tokens=labels.longest) for r in held[1:2]]
    return map((0.25, 0.5)) do max_risk
        fit = fit_continuation_margin(reports[train], targets[train]; max_risk)
        decisions = apply_continuation_margin(fit, held)
        @assert apply_continuation_margin(fit, prompts, labels) == decisions[1:2]
        q = evaluate_continuation_margin(fit, held, targets[.!train])
        println((; max_risk, fit.min_margin, q.count, q.answered, q.correct, q.risk))
        (; fit, decisions, evaluation=q)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_margin.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=512)
    margin_demo(bundle)
end
