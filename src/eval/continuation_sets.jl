# Calibration and prediction need only normalized weights and log weights.
# Reuse these buffers within one batch. Retained outputs own their arrays.
_continuation_set_buffers() = (; indices=Int[], logprobs=Float64[], probabilities=Float64[])

function _continuation_set_distribution!(buffers, report, temperature, ranking)
    (; indices, logprobs, probabilities) = buffers
    d = _continuation_scores!(indices, logprobs, report)
    isnothing(ranking) || d.ranking === ranking || throw(ArgumentError(
        "all calibration and prediction reports must use the same ranking"))
    resize!(probabilities, length(logprobs))
    _normalize_continuations!(probabilities, logprobs, logprobs, d.winner, temperature)
    return (; buffers..., d.ranking)
end

function _continuation_set_coverage(coverage)
    c = _continuation_float(coverage, "coverage")
    0 < c <= 1 || throw(ArgumentError("coverage must be in (0, 1]"))
    return c
end

function _continuation_set_example!(buffers, report, target, temperature, ranking)
    isnothing(target) && throw(ArgumentError(
        "every calibration question must include its correct answer"))
    d = _continuation_set_distribution!(buffers, report, temperature, ranking)
    slot = _continuation_target_slot(report.results, d.indices, target)
    logp = d.logprobs[slot]
    return d, iszero(logp) ? 0.0 : -logp
end

function _continuation_set_rank(n, c)
    # Find the first k with k / (n + 1) >= c. Multiplication alone
    # can round e.g. 3 * nextfloat(2 / 3) down to exactly 2.
    rank = floor(Int, (n + 1) * c)
    rank / (n + 1) < c && (rank += 1)
    return rank
end

function _continuation_set_cutoff!(losses, c)
    n = length(losses)
    rank = _continuation_set_rank(n, c)
    threshold = rank == n + 1 ? Inf : partialsort!(losses, rank)
    return rank, threshold
end

"""
    ContinuationSetCalibration

Immutable split conformal calibration from [`fit_continuation_set`](@ref).
Stores the calibration `count`, requested `coverage`, fixed `temperature`
and `ranking`, order statistic `rank` and resulting NLL `threshold`.
"""
struct ContinuationSetCalibration
    count::Int
    coverage::Float64
    temperature::Float64
    ranking::Symbol
    rank::Int
    threshold::Float64

    function ContinuationSetCalibration(reports, targets, coverage, temperature)
        c = _continuation_set_coverage(coverage)
        t = _continuation_temperature(temperature)
        n = _continuation_evaluation_length(reports, targets)
        losses = Vector{Float64}(undef, n)
        ranking = nothing
        buffers = _continuation_set_buffers()
        for i in 0:(n - 1)
            report, target = reports[begin + i], targets[begin + i]
            d, loss = _continuation_set_example!(buffers, report, target, t, ranking)
            ranking = d.ranking
            losses[i + 1] = loss
        end
        rank, threshold = _continuation_set_cutoff!(losses, c)
        return new(n, c, t, ranking, rank, threshold)
    end
end

"""
    fit_continuation_set(reports, targets; coverage=0.9, temperature=1)

Calibrate split conformal prediction sets using complete, input-order
[`score_hf_continuations`](@ref) reports with one common ranking. Supply a
single report and target or equally long nonempty vectors or tuples.
Each target must be a one-based index of a correct candidate. Duplicate
token sequences count once. An absent answer (`nothing`) is rejected.

The nonconformity score is the negative log probability of the target
under [`continuation_distribution`](@ref). For `n` calibration questions
and `0 < coverage <= 1`, take the k-th smallest score for the least
integer k with `k / (n + 1) >= coverage` in Float64. Rank `n + 1` gives
an infinite threshold and includes every candidate.
Return a [`ContinuationSetCalibration`](@ref).

The finite-sample guarantee is marginal coverage for a new question.
Fix the model, candidate construction, ranking and temperature before
calibration. Use independent calibration data, separate from any temperature
tuning. The calibration and new examples must be exchangeable, and the
correct answer must be present among the candidates on every question.
"""
function fit_continuation_set(reports, targets; coverage=0.9, temperature=1)
    if reports isa NamedTuple
        reports, targets = (reports,), (targets,)
    end
    return ContinuationSetCalibration(reports, targets, coverage, temperature)
end

_continuation_set_distribution!(buffers, calibration, report) =
    _continuation_set_distribution!(buffers, report, calibration.temperature, calibration.ranking)

# Compare log probabilities directly, including the boundary and any
# probability that underflows to zero at the calibrated temperature.
_continuation_set_keep(calibration, logp) = -logp <= calibration.threshold
_continuation_set_size(calibration, d) =
    count(logp -> _continuation_set_keep(calibration, logp), d.logprobs)

function _continuation_set_from_distribution(calibration, d,
        n=_continuation_set_size(calibration, d))
    # Allocate only the two returned arrays, even for an empty set.
    indices = Vector{Int}(undef, n)
    probabilities = Vector{Float64}(undef, n)
    j = 0
    for i in eachindex(d.logprobs)
        _continuation_set_keep(calibration, d.logprobs[i]) || continue
        j += 1
        indices[j] = d.indices[i]
        probabilities[j] = d.probabilities[i]
    end
    n == 1 && return (; indices, probabilities, singleton_index=only(indices))
    return (; indices, probabilities, singleton_index=nothing)
end

function _continuation_prediction_set!(buffers, calibration, report)
    d = _continuation_set_distribution!(buffers, calibration, report)
    return _continuation_set_from_distribution(calibration, d)
end

"""
    continuation_prediction_set(calibration::ContinuationSetCalibration, report)
    continuation_prediction_set(calibration::ContinuationSetCalibration, reports)

Apply [`fit_continuation_set`](@ref)'s threshold to complete reports with
the calibrated ranking. Include every distinct candidate whose negative
log probability is at most the threshold. Ranked subsets are rejected.

Return the first input `indices` in original order and their `probabilities`
from the full distribution, without renormalizing. The set can be empty.
`singleton_index` gives the original index when exactly one candidate
qualifies and `nothing` otherwise. A nonempty vector or tuple of reports
returns a vector of independent sets in the same order.
"""
function continuation_prediction_set(calibration::ContinuationSetCalibration, report)
    buffers = _continuation_set_buffers()
    if report isa Union{AbstractVector,Tuple}
        n = _sampling_length(report, "reports")
        return [_continuation_prediction_set!(buffers, calibration, report[begin + i])
                for i in 0:(n - 1)]
    end
    return _continuation_prediction_set!(buffers, calibration, report)
end

continuation_prediction_set(calibration, report) =
    throw(ArgumentError("expected a calibration from fit_continuation_set"))
