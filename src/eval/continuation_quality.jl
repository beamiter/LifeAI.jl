function _continuation_target_slot(rows, indices, target)
    target isa Integer && !(target isa Bool) && 1 <= target <= length(rows) ||
        throw(ArgumentError("target must be a one-based candidate index or nothing"))
    index = Int(target)
    slot = searchsortedfirst(indices, index)
    slot <= length(indices) && indices[slot] == index && return slot

    # A later occurrence was removed by normalization. Report indices count
    # from one even if the supplied results vector has a different first axis.
    ids = rows[begin + (index - 1)].token_ids
    first_match = findfirst(i -> rows[begin + (i - 1)].token_ids == ids, indices)
    isnothing(first_match) && throw(ArgumentError("target disappeared from the scored candidates"))
    return first_match
end

# With both covered and absent labels, an untyped map widens the result
# to abstract NamedTuples and boxes every row and every scalar reduction.
const _ContinuationQualityRow{I,F} = @NamedTuple{best_index::Int, target_index::I,
    correct::Bool, probability::F, nll::F, brier::F}

function _continuation_quality_row!(indices, scores, probabilities, report, target, temperature)
    (; winner) = _continuation_scores!(indices, scores, report)
    best_index = indices[winner]
    if isnothing(target)
        return (; best_index, target_index=nothing, correct=false,
                probability=nothing, nll=nothing, brier=nothing)
    end
    slot = _continuation_target_slot(report.results, indices, target)
    target_index = indices[slot]
    correct = best_index == target_index
    resize!(probabilities, length(scores))
    _normalize_continuations!(probabilities, scores, scores, winner, temperature)
    probability = probabilities[slot]
    (; nll, brier) = _continuation_losses(probabilities, scores, slot)
    return (; best_index, target_index, correct, probability, nll, brier)
end

function _continuation_losses(probabilities, logprobs, slot)
    logp = logprobs[slot]
    nll = iszero(logp) ? 0.0 : -logp
    # The target probability can round to one while its log still resolves
    # the small residual. All other classes have a target weight of zero.
    residual = expm1(logp)
    # Tiny squared errors may each round to zero while their sum is
    # representable. Scale by a power of two and round only the total.
    tiny = sqrt(floatmin(Float64))
    scale = abs(residual) < tiny * length(probabilities) ? inv(tiny) : 1.0
    squared = sum(eachindex(probabilities)) do i
        abs2(scale * (i == slot ? residual : probabilities[i]))
    end
    return (; nll, brier=squared / abs2(scale))
end

function _continuation_evaluation_length(reports, targets)
    reports isa Union{AbstractVector,Tuple} && targets isa Union{AbstractVector,Tuple} ||
        throw(ArgumentError("expected a report and target or two vectors or tuples"))
    n = _sampling_length(reports, "reports")
    n == _sampling_length(targets, "targets") ||
        throw(ArgumentError("each report must have exactly one target"))
    return n
end

function _continuation_mean_losses(results, covered)
    mean_brier = sum(row -> something(row.brier, 0.0), results) / covered
    # Even a finite mean can overflow if the unscaled losses are summed.
    # Keep zero and infinite maxima unchanged to avoid 0/0 and Inf/Inf.
    peak = maximum(row -> something(row.nll, 0.0), results)
    mean_nll = if iszero(peak) || isinf(peak)
        peak
    else
        scaled = sum(row -> something(row.nll, 0.0) / peak, results)
        (scaled / covered) * peak
    end
    return (; mean_nll, mean_brier)
end

"""
    evaluate_continuations(report, target; temperature=1, summary_only=false)
    evaluate_continuations(reports, targets; temperature=1, summary_only=false)

Evaluate complete [`score_hf_continuations`](@ref) reports against one-based
indices in the original candidate lists. Supply one report and its target,
or equally long nonempty vectors or tuples. Reports may have different
rankings and choices. Use `nothing` when the correct answer is absent.
Duplicate token sequences count once, and a target at any occurrence maps
to its first input index.

Return `count`, `covered`, `correct`, `coverage` and overall `accuracy`.
An absent answer counts as incorrect. Only covered questions contribute to
`covered_accuracy`, `mean_nll` (negative log likelihood in nats) and
`mean_brier` (sum of squared errors across distinct classes per question).
These three fields are `nothing` when no answer is covered.

The result also includes `temperature` and a `results` vector in input order.
Each row gives `best_index`, `target_index`, `correct`, target `probability`,
`nll` and `brier`. Absent answers have `nothing` for the target index and
all three scores. Probabilities are relative to each report's candidates
under [`continuation_distribution`](@ref). To choose a temperature from
separate calibration reports, use [`fit_continuation_temperature`](@ref).

With `summary_only=true`, return the same statistics with `results=nothing`.
Keep only the two losses per question for the original reduction order.
"""
function evaluate_continuations(report::NamedTuple, target; temperature=1, summary_only::Bool=false)
    return evaluate_continuations((report,), (target,); temperature, summary_only)
end

function evaluate_continuations(reports, targets; temperature=1, summary_only::Bool=false)
    t = _continuation_temperature(temperature)
    n = _continuation_evaluation_length(reports, targets)

    if summary_only
        rows = Vector{@NamedTuple{nll::Float64, brier::Float64}}(undef, n)
        return _continuation_quality!(rows, _continuation_summary_losses, reports, targets, t)
    end
    rows = Vector{Union{_ContinuationQualityRow{Int,Float64},
                        _ContinuationQualityRow{Nothing,Nothing}}}(undef, n)
    return _continuation_quality!(rows, identity, reports, targets, t)
end

_continuation_summary_losses(row) = (; nll=something(row.nll, 0.0), brier=something(row.brier, 0.0))

function _continuation_quality!(rows, project, reports, targets, t)
    # Pair by position even when the two input vectors have different axes.
    indices, scores, probabilities = Int[], Float64[], Float64[]
    n = length(rows)
    covered = correct = 0
    for i in 0:(n - 1)
        row = _continuation_quality_row!(indices, scores, probabilities,
                                         reports[begin + i], targets[begin + i], t)
        covered += !isnothing(row.target_index)
        correct += row.correct
        rows[i + 1] = project(row)
    end
    covered_accuracy = mean_nll = mean_brier = nothing
    if covered > 0
        covered_accuracy = correct / covered
        (; mean_nll, mean_brier) = _continuation_mean_losses(rows, covered)
    end
    results = project === identity ? rows : nothing
    return (; count=n, covered, correct, coverage=covered / n, accuracy=correct / n,
            covered_accuracy, mean_nll, mean_brier, temperature=t, results)
end
