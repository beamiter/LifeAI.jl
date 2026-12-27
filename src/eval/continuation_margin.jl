# The winner is selected before any temperature scaling. Duplicate token
# sequences cannot become the runner-up or change a margin.
_continuation_margin_buffers() = (; indices=Int[], scores=Float64[])

function _continuation_margin_row!(buffers, report, ranking)
    d = _continuation_scores!(buffers.indices, buffers.scores, report)
    return _continuation_margin_from_scores(d, ranking)
end

function _continuation_margin_from_scores(d, ranking)
    isnothing(ranking) || d.ranking === ranking ||
        throw(ArgumentError("all reports must use the same ranking"))
    length(d.scores) >= 2 || throw(ArgumentError("need two distinct candidates"))
    second = -Inf
    for i in eachindex(d.scores)
        i == d.winner || (second = max(second, d.scores[i]))
    end
    margin = d.scores[d.winner] - second
    isfinite(margin) || throw(ArgumentError("candidate margin must be finite"))
    return (; d.ranking, d.indices, winner=d.indices[d.winner], margin)
end

function _continuation_margin_target(report, row, target)
    isnothing(target) && return nothing
    return row.indices[_continuation_target_slot(report.results, row.indices, target)]
end

const _ContinuationMarginPoint = @NamedTuple{min_margin::Float64, answered::Int,
    correct::Int, errors::Int, answer_rate::Float64, risk::Float64, accuracy::Float64}

# Only the end of a block of equal margins can be reached by a threshold.
# Risk can decrease again after exceeding the limit, so visit every block.
function _continuation_margin_sweep!(rows, n, max_risk)
    # A nonzero margin has an unused sign bit. Positive entries are hits
    # and negative entries misses, so sorting by magnitude keeps every bit
    # of the threshold. The order within an equal-margin block is irrelevant.
    if !issorted(rows; by=abs, rev=true)
        if issorted(rows; by=abs)
            reverse!(rows)
        else
            sort!(rows; by=abs, rev=true, alg=QuickSort)
        end
    end
    # Allocate one output per distinct threshold, even for very skewed
    # batches. All-tie batches have no positive margin and no points.
    last_in_block(i) = i == length(rows) || abs(rows[i]) != abs(rows[i + 1])
    points = Vector{_ContinuationMarginPoint}(undef, count(last_in_block, eachindex(rows)))
    selected = nothing
    correct = j = 0
    for i in eachindex(rows)
        correct += rows[i] > 0
        last_in_block(i) || continue
        margin = abs(rows[i])
        errors = i - correct
        risk = errors / i
        j += 1
        points[j] = (; min_margin=margin, answered=i, correct, errors,
                     answer_rate=i / n, risk, accuracy=correct / i)
        risk <= max_risk && (selected = margin)
    end
    return selected, points
end

"""
    ContinuationMarginCalibration

The result of [`fit_continuation_margin`](@ref). The chosen `min_margin`
is independent of the diagnostic `points` vector. A value of `nothing`
means to abstain on every question.
"""
struct ContinuationMarginCalibration
    count::Int
    ranking::Symbol
    max_risk::Float64
    min_margin::Union{Nothing,Float64}
    points::Vector{_ContinuationMarginPoint}

    function ContinuationMarginCalibration(reports, targets, max_risk)
        limit = _continuation_float(max_risk, "max_risk")
        0 <= limit <= 1 || throw(ArgumentError("max_risk must be in [0, 1]"))
        n = _continuation_evaluation_length(reports, targets)
        rows = sizehint!(Float64[], n)
        ranking = nothing
        buffers = _continuation_margin_buffers()
        for i in 0:(n - 1)
            report = reports[begin + i]
            row = _continuation_margin_row!(buffers, report, ranking)
            ranking = row.ranking
            target = _continuation_margin_target(report, row, targets[begin + i])
            iszero(row.margin) || push!(rows, row.winner == target ? row.margin : -row.margin)
        end
        selected, points = _continuation_margin_sweep!(rows, n, limit)
        return new(n, ranking, limit, selected, points)
    end
end

"""
    fit_continuation_margin(reports, targets; max_risk=0.25)

Select the positive score margin that answers the most calibration questions
with empirical error rate at most `max_risk` in [0, 1]. This is a constraint
on the calibration sample only. Evaluate the fixed threshold on separate data.

Supply one complete [`score_hf_continuations`](@ref) report and target, or
equally long nonempty vectors or tuples. Use one ranking throughout and at
least two distinct token sequences per question. Targets are one-based input
indices. An absent answer (`nothing`) counts as an error if answered.

The margin is the difference between the scores of the two highest-ranked
distinct token sequences. Scores and margins must be finite in Float64.
Tied winners always abstain. Each distinct positive calibration margin gives
one point, admitting all margins at least that large. Equal margins enter
together. Return a [`ContinuationMarginCalibration`](@ref) with question
`count`, `ranking`, `max_risk`, selected `min_margin` (or `nothing` if no
point qualifies), and `points` in decreasing threshold order. Each point
contains `min_margin`, `answered`, `correct`, `errors`, `answer_rate`,
`risk` and `accuracy`. Risk and accuracy are conditional on answering. Even
`max_risk=1` uses an observed margin, so new questions can still be skipped.
"""
function fit_continuation_margin(reports, targets; max_risk=0.25)
    if reports isa NamedTuple
        reports, targets = (reports,), (targets,)
    end
    return ContinuationMarginCalibration(reports, targets, max_risk)
end

_margin_calibration(fit::ContinuationMarginCalibration) = fit
_margin_calibration(_) = throw(ArgumentError("expected a margin calibration or audit"))
_checked_margin(::ContinuationMarginCalibration, decision) = decision

function _continuation_margin_choice(policy, row)
    fit = _margin_calibration(policy)
    reason = _hf_margin_reason(row.margin, fit.min_margin)
    reason === :accepted || return (; best_index=nothing, row.margin, reason)
    return _checked_margin(policy, (; best_index=row.winner, row.margin, reason))
end

"""
    apply_continuation_margin(fit, report)
    apply_continuation_margin(fit, reports)
    apply_continuation_margin(fit, prompt::HFScoringPrompt, candidates)
    apply_continuation_margin(fit, prompts, candidates)

Apply a fixed [`fit_continuation_margin`](@ref) result without using labels.
Pass an [`audit_continuation_margin`](@ref) result instead to withhold
otherwise accepted answers on a failed audit (`:audit_rejected`).
Supply complete reports with the fitted ranking or a prepared prompt and
candidates for exact top-two search. Return `best_index` (first occurrence
of the winning token sequence or `nothing`), `margin` and `reason`. A tie
takes precedence over `:no_threshold`. Other reasons are `:low_margin`
and `:accepted`. Equality with the threshold is accepted. A nonempty vector
or tuple of reports or prepared prompts returns one independent decision
per input, in order. A batch of prompts shares the candidate list.
"""
function apply_continuation_margin(policy, report)
    fit = _margin_calibration(policy)
    buffers = _continuation_margin_buffers()
    decide(r) = _continuation_margin_choice(policy, _continuation_margin_row!(buffers, r, fit.ranking))
    if report isa Union{AbstractVector,Tuple}
        n = _sampling_length(report, "reports")
        return [decide(report[begin + i]) for i in 0:(n - 1)]
    end
    return decide(report)
end

function _continuation_margin_from_top(policy, top)
    fit = _margin_calibration(policy)
    (; best_index, margin, reason) = _hf_continuation_decision(top, fit.min_margin)
    return _checked_margin(policy, (; best_index, margin, reason))
end

function apply_continuation_margin(policy, prompt::HFScoringPrompt, candidates)
    fit = _margin_calibration(policy)
    top = top_hf_continuations(prompt, candidates; k=2, ranking=fit.ranking, distinct=true)
    return _continuation_margin_from_top(policy, top)
end

function apply_continuation_margin(policy, prompts::Union{AbstractVector,Tuple}, candidates)
    fit = _margin_calibration(policy)
    return _hf_top_group(prompts, candidates, 2, fit.ranking, true) do top
        _continuation_margin_from_top(policy, top)
    end
end

function _continuation_margin_result!(buffers, policy, report, target)
    row = _continuation_margin_row!(buffers, report, _margin_calibration(policy).ranking)
    target_index = _continuation_margin_target(report, row, target)
    decision = _continuation_margin_choice(policy, row)
    correct = decision.reason === :accepted && decision.best_index == target_index
    return decision, target_index, correct
end

_continuation_margin_report(d, target_index, correct) =
    (; d.best_index, d.margin, d.reason, target_index, correct)

# Abstentions and absent targets are independent. Preserve each concrete
# row type without widening a mixed batch to abstract NamedTuples.
const _ContinuationMarginResult{I,T} = @NamedTuple{best_index::I, margin::Float64, reason::Symbol,
    target_index::T, correct::Bool}
const _ContinuationMarginResults = Vector{Union{
    _ContinuationMarginResult{Int,Int}, _ContinuationMarginResult{Nothing,Int},
    _ContinuationMarginResult{Int,Nothing}, _ContinuationMarginResult{Nothing,Nothing}}}

# A count-only evaluation or audit validates every label but skips the rows.
function _continuation_margin_batch!(results, policy, reports, targets, n)
    buffers = _continuation_margin_buffers()
    answered = correct = 0
    for i in 0:(n - 1)
        d, target_index, hit = _continuation_margin_result!(
            buffers, policy, reports[begin + i], targets[begin + i])
        answered += d.reason === :accepted
        correct += hit
        if results !== nothing
            results[i + 1] = _continuation_margin_report(d, target_index, hit)
        end
    end
    return (; answered, correct)
end

"""
    evaluate_continuation_margin(fit, reports, targets; summary_only=false)

Evaluate a fixed margin or an [`audit_continuation_margin`](@ref) result
on held-out complete reports with the same input conventions as
[`fit_continuation_margin`](@ref). Return question `count`,
`answered`, `correct`, `errors`, `answer_rate`, `risk` and `accuracy`. Only
answered questions contribute to errors and correct answers. Both risk
and accuracy are `nothing` if all questions were skipped. The `results`
vector adds `target_index` (first matching index or `nothing`) and
`correct` (false for abstentions) to each [`apply_continuation_margin`](@ref)
decision in input order. Set `summary_only=true` to return the same statistics
with `results=nothing`, without retaining per-question decisions.
"""
function evaluate_continuation_margin(policy, reports, targets; summary_only::Bool=false)
    _margin_calibration(policy)
    if reports isa NamedTuple
        reports, targets = (reports,), (targets,)
    end
    n = _continuation_evaluation_length(reports, targets)
    results = summary_only ? nothing : _ContinuationMarginResults(undef, n)
    (; answered, correct) = _continuation_margin_batch!(results, policy, reports, targets, n)
    errors = answered - correct
    risk = iszero(answered) ? nothing : errors / answered
    accuracy = iszero(answered) ? nothing : correct / answered
    return (; count=n, answered, correct, errors, answer_rate=answered / n, risk, accuracy, results)
end
