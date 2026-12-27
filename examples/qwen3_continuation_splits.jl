# OPENBLAS_NUM_THREADS=1 julia --project=. -O0 examples/qwen3_continuation_splits.jl MODEL_DIR
include("qwen3_continuation_calibration.jl")

function subject_splits_demo(bundle)
    inputs = mmlu_calibration_reports(bundle)
    reports = [inputs.calibration_reports; inputs.reports]
    targets = [inputs.calibration_targets; inputs.targets]
    subjects = [inputs.calibration_subjects; inputs.subjects]
    names = unique(subjects)
    ids = Dict(name => i for (i, name) in enumerate(names))
    groups = [ids[subject] for subject in subjects]
    @assert length(names) == 8 && all(i -> count(==(i), groups) == 2, eachindex(names))

    # Calibrate on the two questions of one subject, evaluate on the other
    # seven. This deliberately changes subjects between fit and evaluation.
    for coverage in (0.25, 0.5, 0.9)
        run = evaluate_continuation_splits(reports, targets, groups; coverage)
        println((; coverage, changed_hits=count(r -> 0 < r.hits < length(names) - 1, run.results),
                 changed_sizes=count(r -> r.min_size != r.max_size, run.results)))
        for s in run.splits
            println((; subject=names[s.group], s.rank, s.threshold, s.hits, s.count, s.mean_size))
        end
    end
    return inputs
end

if abspath(PROGRAM_FILE) == @__FILE__
    length(ARGS) == 1 ||
        error("usage: julia --project=. examples/qwen3_continuation_splits.jl MODEL_DIR")
    spec = qwen3_dense_spec(:qwen3_0_6b)
    bundle = load_hf_qwen3_bundle(only(ARGS); variant=spec.variant, revision=spec.revision,
                                  max_seq_len=512)
    subject_splits_demo(bundle)
end
