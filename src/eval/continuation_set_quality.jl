function _continuation_set_result!(buffers, calibration, report, target)
    d = _continuation_set_distribution!(buffers, calibration, report)
    prediction = _continuation_set_from_distribution(calibration, d)
    target_index = if isnothing(target)
        nothing
    else
        slot = _continuation_target_slot(report.results, d.indices, target)
        d.indices[slot]
    end
    hit = !isnothing(target_index) && target_index in prediction.indices
    return (; prediction..., target_index, hit)
end

"""
    evaluate_continuation_sets(calibration, reports, targets)
    evaluate_continuation_sets(calibration, report, target)

Measure a fixed [`ContinuationSetCalibration`](@ref) on separate, labeled
questions. Supply complete scoring reports and one-based answer indices as
for [`evaluate_continuations`](@ref). A target of `nothing` records a miss
when the correct answer is absent from the choices. The conformal coverage
guarantee requires the correct answer to be available.

Return `count`, `hits`, observed `coverage` (hits divided by all questions),
`mean_size`, `empty_count`, `singleton_count` and `singleton_accuracy`
(fraction of singletons that hit, or `nothing` when there are none).
Each entry of `results` adds the first matching `target_index` and a Boolean
`hit` to the output of [`continuation_prediction_set`](@ref).
"""
function evaluate_continuation_sets(calibration, report::NamedTuple, target)
    return evaluate_continuation_sets(calibration, (report,), (target,))
end

function evaluate_continuation_sets(calibration, reports, targets)
    calibration isa ContinuationSetCalibration ||
        throw(ArgumentError("expected a calibration from fit_continuation_set"))
    n = _continuation_evaluation_length(reports, targets)
    buffers = _continuation_set_buffers()
    results = map(0:(n - 1)) do i
        _continuation_set_result!(buffers, calibration, reports[begin + i], targets[begin + i])
    end
    hits = count(r -> r.hit, results)
    mean_size = sum(r -> length(r.indices), results) / n
    empty_count = count(r -> isempty(r.indices), results)
    singleton_count = count(r -> !isnothing(r.singleton_index), results)
    singleton_hits = count(r -> !isnothing(r.singleton_index) && r.hit, results)
    singleton_accuracy = iszero(singleton_count) ? nothing : singleton_hits / singleton_count
    return (; count=n, hits, coverage=hits / n, mean_size, empty_count,
            singleton_count, singleton_accuracy, results)
end
