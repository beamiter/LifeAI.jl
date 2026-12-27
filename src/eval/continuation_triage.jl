abstract type _ContinuationTriageRule end

"""
    ContinuationTriage

An audited answer policy with a separate prediction-set calibration for
questions it declines. Construct with [`fit_continuation_triage`](@ref).
"""
struct ContinuationTriage <: _ContinuationTriageRule
    audit::ContinuationMarginAudit
    count::Int
    calibration_count::Int
    coverage::Float64
    temperature::Float64
    calibration::Union{Nothing,ContinuationSetCalibration}

    function ContinuationTriage(audit::ContinuationMarginAudit, reports, targets, coverage, temperature)
        c = _continuation_set_coverage(coverage)
        t = _continuation_temperature(temperature)
        n = _continuation_evaluation_length(reports, targets)
        # Route before looking at the answer. Coverage assumes exchangeability
        # within the fixed decision rule's abstentions.
        buffers = _continuation_margin_buffers()
        rejected = Int[]
        for i in 0:(n - 1)
            report = reports[begin + i]
            row = _continuation_margin_row!(buffers, report, audit.fit.ranking)
            if _continuation_margin_choice(audit, row).reason === :accepted
                _continuation_margin_target(report, row, targets[begin + i])
            else
                push!(rejected, i + 1)
            end
        end
        calibration = if isempty(rejected)
            nothing
        else
            subset(xs) = xs isa Vector ? view(xs, rejected) :
                [xs[begin + (i - 1)] for i in rejected]
            fit_continuation_set(subset(reports), subset(targets); coverage=c, temperature=t)
        end
        return new(audit, n, length(rejected), c, t, calibration)
    end
end

"""
    fit_continuation_triage(audit, reports, targets; coverage=0.9, temperature=1)

Freeze an [`audit_continuation_margin`](@ref) decision rule and calibrate
[`fit_continuation_set`](@ref) on the questions it declines in a fresh sample.
Supply complete scoring reports with the audited ranking and one-based
targets. The correct answer must be present on each declined question.
A missing target (`nothing`) is allowed on automatically answered questions.

Return a [`ContinuationTriage`](@ref) with the `audit`, sample `count`,
declined `calibration_count`, `coverage`, `temperature` and set `calibration`.
When all questions were answered the calibration is `nothing`, and future
abstentions go directly to review.

Keep margin fitting, audit, set calibration and final evaluation disjoint.
Fix temperature and coverage before set calibration. Under exchangeability
within the declined population the conformal coverage applies to the raw
sets there. It does not guarantee coverage among displayed shortlists.
"""
function fit_continuation_triage(audit, reports, targets; coverage=0.9, temperature=1)
    audit isa ContinuationMarginAudit ||
        throw(ArgumentError("expected an audit from audit_continuation_margin"))
    if reports isa NamedTuple
        reports, targets = (reports,), (targets,)
    end
    return ContinuationTriage(audit, reports, targets, coverage, temperature)
end

# A decision borrows the selected indices until the next row. Public calls
# return fresh vectors. Count-only audits never have to copy these indices.
_triage_buffers() = (; _continuation_margin_buffers()..., probabilities=Float64[], selected=Int[])

_triage_ranking(policy::ContinuationTriage) = policy.audit.fit.ranking

function _triage_row!(buffers, policy::ContinuationTriage, report)
    (; indices, scores, probabilities, selected) = buffers
    empty!(selected)
    d = _continuation_scores!(indices, scores, report)
    row = _continuation_margin_from_scores(d, _triage_ranking(policy))
    decision = _continuation_margin_choice(policy.audit, row)
    if decision.reason === :accepted
        push!(selected, row.winner)
        return (; action=:answer, decision.reason), row
    end
    # Never expose scores or a singleton as a side effect of abstention.
    calibration = policy.calibration
    if !isnothing(calibration) && isfinite(calibration.threshold) && length(indices) > 2
        resize!(probabilities, length(scores))
        _normalize_continuations!(probabilities, scores, scores, d.winner, policy.temperature)
        for i in eachindex(scores)
            -scores[i] <= calibration.threshold && push!(selected, indices[i])
        end
        if 2 <= length(selected) < length(indices)
            return (; action=:shortlist, decision.reason), row
        end
        empty!(selected)
    end
    return (; action=:review, decision.reason), row
end

"""
    apply_continuation_triage(policy, report)
    apply_continuation_triage(policy, reports)
    apply_continuation_triage(policy, prompt_or_prompts, candidates)

Return `action`, the original audited decision `reason` and one-based
`indices` in input order, keeping only the first occurrence of each token
sequence. Only an audited acceptance gives `:answer` and one index. A
`:shortlist` offers at least two and fewer than all distinct options for
human review. Otherwise `:review` returns no indices. No scores are returned.

Pass an [`audit_continuation_shortlists`](@ref) result to suppress shortlists
on a failed audit. A suppressed shortlist returns `:review` with reason
`:shortlist_rejected` and no indices. All other decisions are unchanged.

Supply complete reports or prepared scoring prompts and a shared candidate
list. Unlike top-two decisions, prediction sets need all candidate scores.
A nonempty batch returns a vector of independent decisions in input order.
"""
function apply_continuation_triage(policy::_ContinuationTriageRule, report)
    buffers = _triage_buffers()
    function decide(r)
        choice, _ = _triage_row!(buffers, policy, r)
        return (; choice..., indices=copy(buffers.selected))
    end
    if report isa Union{AbstractVector,Tuple}
        n = _sampling_length(report, "reports")
        return [decide(report[begin + i]) for i in 0:(n - 1)]
    end
    return decide(report)
end

function apply_continuation_triage(policy::_ContinuationTriageRule,
                                   prompts::Union{HFScoringPrompt,AbstractVector,Tuple}, candidates)
    reports = score_hf_continuations(prompts, candidates; ranking=_triage_ranking(policy))
    return apply_continuation_triage(policy, reports)
end

function _triage_result!(buffers, policy, report, target)
    choice, row = _triage_row!(buffers, policy, report)
    target_index = _continuation_margin_target(report, row, target)
    hit = choice.action === :review ? nothing : target_index in buffers.selected
    return choice, target_index, hit
end

_triage_report(choice, indices, target_index, hit) =
    (; choice.action, choice.reason, indices, target_index, hit)

# As in margin evaluation, retain the concrete row types in a mixed batch.
# Here a missing hit denotes review, independently of the target's presence.
const _ContinuationTriageResult{T,H} = @NamedTuple{action::Symbol, reason::Symbol, indices::Vector{Int},
    target_index::T, hit::H}
const _ContinuationTriageResults = Vector{Union{
    _ContinuationTriageResult{Int,Bool}, _ContinuationTriageResult{Nothing,Bool},
    _ContinuationTriageResult{Int,Nothing}, _ContinuationTriageResult{Nothing,Nothing}}}

# Accumulate while the current row still owns the reusable selection buffer.
# Only callers requesting individual decisions need an independent copy.
function _triage_batch!(results, policy, reports, targets, n)
    buffers = _triage_buffers()
    answered = correct = shortlisted = shortlist_hits = total_size = 0
    for i in 0:(n - 1)
        choice, target_index, hit = _triage_result!(
            buffers, policy, reports[begin + i], targets[begin + i])
        if choice.action === :answer
            answered += 1
            correct += hit
        elseif choice.action === :shortlist
            shortlisted += 1
            shortlist_hits += hit
            total_size += length(buffers.selected)
        end
        if results !== nothing
            results[i + 1] = _triage_report(choice, copy(buffers.selected), target_index, hit)
        end
    end
    return (; answered, correct, shortlisted, shortlist_hits, total_size)
end

"""
    evaluate_continuation_triage(policy, reports, targets; summary_only=false)

Pass either a [`ContinuationTriage`](@ref) or the result of
[`audit_continuation_shortlists`](@ref). Only visible hints count as shortlists.
Compare audited answers, unranked shortlists and full reviews on a separate
test sample. Only automatic answers contribute to `correct`, `errors` and
`risk`. Only displayed shortlists contribute to `shortlist_hits`,
`shortlist_coverage` and `mean_shortlist_size`. Rates and means with no
observations are `nothing`. The counts `answered`, `shortlisted` and
`reviewed` partition `count`.

Each entry of `results` adds the first matching `target_index` and `hit`
to the [`apply_continuation_triage`](@ref) decision. An absent target
(`nothing`) is a miss for answers and shortlists. Full reviews have no
prediction and `hit=nothing`. Set `summary_only=true` to return the same
statistics with `results=nothing`, without retaining decisions or shortlists.
"""
function evaluate_continuation_triage(policy::_ContinuationTriageRule, reports, targets;
                                      summary_only::Bool=false)
    if reports isa NamedTuple
        reports, targets = (reports,), (targets,)
    end
    n = _continuation_evaluation_length(reports, targets)
    results = summary_only ? nothing : _ContinuationTriageResults(undef, n)
    (; answered, correct, shortlisted, shortlist_hits, total_size) =
        _triage_batch!(results, policy, reports, targets, n)
    errors = answered - correct
    risk = iszero(answered) ? nothing : errors / answered
    shortlist_coverage = iszero(shortlisted) ? nothing : shortlist_hits / shortlisted
    mean_shortlist_size = iszero(shortlisted) ? nothing : total_size / shortlisted
    return (; count=n, answered, correct, errors, risk, shortlisted, shortlist_hits,
            shortlist_coverage, mean_shortlist_size, reviewed=n - answered - shortlisted, results)
end
