# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_sets.jl MODEL_DIR
include("qwen3_continuation_calibration.jl")

function set_demo(bundle)
    inputs = mmlu_calibration_reports(bundle)
    (; calibration_reports, calibration_targets, reports, targets) = inputs
    # Fix the temperature before calibration. Reuse the same model scores
    # across coverage levels, keeping evaluation labels out of the fit.
    for coverage in (0.5, 0.8, 0.9)
        fit = fit_continuation_set(calibration_reports, calibration_targets; coverage)
        q = evaluate_continuation_sets(fit, reports, targets)
        predictions = continuation_prediction_set(fit, reports)
        @assert all(p.indices == r.indices for (p, r) in zip(predictions, q.results))
        println((; requested_coverage=coverage, fit.rank, fit.threshold, q.hits, q.count,
                 observed_coverage=q.coverage, q.mean_size, q.empty_count,
                 q.singleton_count, q.singleton_accuracy))
    end
    return inputs
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_sets.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=512)
    set_demo(bundle)
end
