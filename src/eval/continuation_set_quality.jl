_continuation_set_report(p, target_index, hit) =
    (; p.indices, p.probabilities, p.singleton_index, target_index, hit)

function _continuation_set_result!(totals, buffers, calibration, report, target, summary_only)
    d = _continuation_set_distribution!(buffers, calibration, report)
    target_index, hit = if isnothing(target)
        nothing, false
    else
        slot = _continuation_target_slot(report.results, d.indices, target)
        d.indices[slot], _continuation_set_keep(calibration, d.logprobs[slot])
    end
    size = _continuation_set_size(calibration, d)
    hits, retained, empty, singles, single_hits = totals[]
    totals[] = (hits + hit, retained + size, empty + iszero(size), singles + (size == 1),
                single_hits + (size == 1 && hit))
    summary_only && return nothing
    prediction = _continuation_set_from_distribution(calibration, d, size)
    return _continuation_set_report(prediction, target_index, hit)
end

"""
    evaluate_continuation_sets(calibration, reports, targets; summary_only=false)
    evaluate_continuation_sets(calibration, report, target; summary_only=false)

Measure a fixed [`ContinuationSetCalibration`](@ref) on separate, labeled
questions. Supply complete scoring reports and one-based answer indices as
for [`evaluate_continuations`](@ref). A target of `nothing` records a miss
when the correct answer is absent from the choices. The conformal coverage
guarantee requires the correct answer to be available.

Return `count`, `hits`, observed `coverage` (hits divided by all questions),
`mean_size`, `empty_count`, `singleton_count` and `singleton_accuracy`
(fraction of singletons that hit, or `nothing` when there are none).
Each entry of `results` adds the first matching `target_index` and a Boolean
`hit` to the output of [`continuation_prediction_set`](@ref). With `summary_only=true`,
return the same statistics and `results=nothing` without retaining predictions.
All reports and targets are still validated.
"""
function evaluate_continuation_sets(calibration, report::NamedTuple, target; summary_only::Bool=false)
    return evaluate_continuation_sets(calibration, (report,), (target,); summary_only)
end

function evaluate_continuation_sets(calibration, reports, targets; summary_only::Bool=false)
    calibration isa ContinuationSetCalibration ||
        throw(ArgumentError("expected a calibration from fit_continuation_set"))
    n = _continuation_evaluation_length(reports, targets)
    buffers = _continuation_set_buffers()
    # Count while each row is concrete. Mixed singleton and target types
    # otherwise require several passes over an abstract vector of results.
    totals = Ref((0, 0, 0, 0, 0))
    visit(i, short) = _continuation_set_result!(totals, buffers, calibration, reports[begin + i],
                                                targets[begin + i], short)
    results = summary_only ? foreach(i -> visit(i, true), 0:(n - 1)) :
                             map(i -> visit(i, false), 0:(n - 1))
    hits, retained, empty_count, singleton_count, singleton_hits = totals[]
    mean_size = retained / n
    singleton_accuracy = iszero(singleton_count) ? nothing : singleton_hits / singleton_count
    return (; count=n, hits, coverage=hits / n, mean_size, empty_count,
            singleton_count, singleton_accuracy, results)
end
