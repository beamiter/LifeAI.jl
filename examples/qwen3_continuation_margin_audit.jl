# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_margin_audit.jl MODEL_DIR
include("qwen3_continuation_calibration.jl")

function margin_audit_demo(bundle, data=mmlu_three_groups(bundle))
    (; groups, reports, targets) = data
    train, review, test = (groups .== g for g in 0:2)
    held = reports[test]
    labels = prepare_hf_candidates(bundle, [" A", " B", " C", " D"])
    prompts = [prepare_hf_scoring(bundle, r.prompt_ids; cache=:static,
                                  max_candidate_tokens=labels.longest) for r in held[1:2]]
    # Exercise three code paths. The permissive limit of 1 is a positive
    # control, not a deployment recommendation or a search over audit data.
    return map((0.25, 0.5, 1.0)) do max_risk
        fit = fit_continuation_margin(reports[train], targets[train]; max_risk)
        audit = audit_continuation_margin(fit, reports[review], targets[review])
        decisions = apply_continuation_margin(audit, held)
        @assert apply_continuation_margin(audit, prompts, labels) == decisions[1:2]
        baseline = evaluate_continuation_margin(fit, held, targets[test])
        evaluation = evaluate_continuation_margin(audit, held, targets[test])
        println((; max_risk, fit.min_margin, audit.status, audit.answered,
                  audit.errors, audit.upper_risk, before=baseline.answered,
                  after=evaluation.answered, evaluation.risk))
        (; fit, audit, baseline, evaluation)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_margin_audit.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=512)
    margin_audit_demo(bundle)
end
