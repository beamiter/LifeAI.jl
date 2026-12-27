# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_shortlist_audit.jl MODEL_DIR
include("qwen3_continuation_calibration.jl")

function shortlist_audit_demo(bundle, data=mmlu_grouped_reports(bundle, 5))
    (; items, groups, reports, targets) = data
    train, check, sets, hints, test = (groups .== g for g in 0:4)
    fit = fit_continuation_margin(reports[train], targets[train])
    answers = audit_continuation_margin(fit, reports[check], targets[check])
    held = reports[test]
    ids = [item.id for item in items[test]]
    labels = prepare_hf_candidates(bundle, [" A", " B", " C", " D"])
    prompts = [prepare_hf_scoring(bundle, r.prompt_ids; cache=:static,
                                  max_candidate_tokens=labels.longest) for r in held[1:2]]

    # With eight set calibration questions the second target requires a
    # full prediction set. Neither configuration uses the test labels to decide.
    return map((0.75, 0.9)) do coverage
        policy = fit_continuation_triage(answers, reports[sets], targets[sets]; coverage)
        audit = audit_continuation_shortlists(policy, reports[hints], targets[hints])
        choices = apply_continuation_triage(audit, held)
        @assert apply_continuation_triage(audit, prompts, labels) == choices[1:2]
        before = evaluate_continuation_triage(policy, held, targets[test])
        evaluation = evaluate_continuation_triage(audit, held, targets[test])
        println((; coverage, audit.status, audit.shortlisted, audit.misses, audit.upper_miss,
                   before=before.shortlisted, after=evaluation.shortlisted,
                   evaluation.answered, evaluation.reviewed))
        (; audit, before, evaluation, ids)
    end
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 || error("usage: julia --project=. examples/qwen3_shortlist_audit.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=512)
    shortlist_audit_demo(bundle)
end
