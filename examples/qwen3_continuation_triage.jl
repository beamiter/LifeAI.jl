# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_triage.jl MODEL_DIR
include("qwen3_continuation_calibration.jl")

function triage_demo(bundle, data=mmlu_grouped_reports(bundle, 4))
    (; groups, reports, targets) = data
    train, review, sets, test = (groups .== g for g in 0:3)
    fit = fit_continuation_margin(reports[train], targets[train])
    audit = audit_continuation_margin(fit, reports[review], targets[review])
    held = reports[test]
    labels = prepare_hf_candidates(bundle, [" A", " B", " C", " D"])
    prompts = [prepare_hf_scoring(bundle, r.prompt_ids; cache=:static,
                                  max_candidate_tokens=labels.longest) for r in held[1:2]]
    # Contrast a finite threshold with the full-set boundary for eight
    # calibration questions. Keep the answer audit fixed throughout.
    return map((0.75, 0.9)) do coverage
        policy = fit_continuation_triage(audit, reports[sets], targets[sets]; coverage)
        choices = apply_continuation_triage(policy, held)
        @assert apply_continuation_triage(policy, prompts, labels) == choices[1:2]
        evaluation = evaluate_continuation_triage(policy, held, targets[test])
        q = evaluation
        println((; coverage, audit.status, policy.calibration_count, q.count, q.answered,
                   q.shortlisted, q.shortlist_hits, q.mean_shortlist_size, q.reviewed))
        (; policy, evaluation)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_triage.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=512)
    triage_demo(bundle)
end
