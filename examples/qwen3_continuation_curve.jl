# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_curve.jl MODEL_DIR
include("qwen3_continuation_calibration.jl")

function coverage_curve_demo(bundle)
    (; items, groups, reports, targets) = mmlu_three_groups(bundle)
    coverages = (0.25, 0.5, 0.75, 0.8, 0.85, 0.9, 0.95)
    curve = evaluate_continuation_curve(reports, targets, groups; coverages)
    for p in curve.points
        println((; p.target, p.min_coverage, p.max_coverage, p.below_target_groups,
                 p.mean_excluded, p.always_hit, p.always_narrow_hit, p.always_keep_all))
    end
    return (; items, groups, reports, targets, curve)
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_curve.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=512)
    coverage_curve_demo(bundle)
end
