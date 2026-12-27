"""
    ContinuationShortlistAudit

The fixed `policy` and the result of [`audit_continuation_shortlists`](@ref).
Of `count` questions, `shortlisted` would have displayed a hint and `misses`
of those hints would have excluded the correct answer. Both `miss_rate`
and `upper_miss` are `nothing` when no hint was eligible.
"""
struct ContinuationShortlistAudit <: _ContinuationTriageRule
    policy::ContinuationTriage
    max_miss::Float64
    confidence::Float64
    count::Int
    shortlisted::Int
    misses::Int
    miss_rate::Union{Nothing,Float64}
    upper_miss::Union{Nothing,Float64}
    status::Symbol
    passed::Bool

    function ContinuationShortlistAudit(policy::ContinuationTriage, reports, targets, max_miss, confidence)
        limit = _continuation_float(max_miss, "max_miss")
        0 <= limit <= 1 || throw(ArgumentError("max_miss must be in [0, 1]"))
        c = _continuation_float(confidence, "confidence")
        0 < c < 1 || throw(ArgumentError("confidence must be in (0, 1)"))
        n = _continuation_evaluation_length(reports, targets)
        # Validate all labels but retain only counts from the display rule.
        buffers = _triage_buffers()
        shortlisted = misses = 0
        for i in 0:(n - 1)
            choice, _, hit = _triage_result!(
                buffers, policy, reports[begin + i], targets[begin + i])
            if choice.action === :shortlist
                shortlisted += 1
                misses += !hit
            end
        end
        rate = iszero(shortlisted) ? nothing : misses / shortlisted
        upper = _margin_risk_upper(misses, shortlisted, c)
        status = if iszero(shortlisted)
            :no_shortlists
        elseif upper <= limit
            :passed
        else
            :above_limit
        end
        return new(policy, limit, c, n, shortlisted, misses, rate, upper, status, status === :passed)
    end
end

"""
    audit_continuation_shortlists(policy, reports, targets; max_miss=0.1, confidence=0.95)

Audit a fixed [`fit_continuation_triage`](@ref) policy on independent data.
Use complete reports and one-based targets as in [`evaluate_continuation_triage`](@ref).
A missing correct option (`nothing`) counts as a miss for a displayed hint.
Neither automatic answers nor reviews without a hint enter the denominator.

Return a [`ContinuationShortlistAudit`](@ref). Its `passed` flag is true only
if there is at least one shortlist and the one-sided Clopper-Pearson upper
bound on its conditional miss probability is at most `max_miss`. The status
is `:passed`, `:above_limit` or `:no_shortlists`. Pass the audit in place of
the policy to [`apply_continuation_triage`](@ref) or
[`evaluate_continuation_triage`](@ref) to withhold hints after a failed audit.
The automatic answer rule is unaffected.

Fix the policy, limit and confidence before seeing the audit sample. The
bound assumes independent, identically distributed questions. Keep margin
fitting, answer audit, set calibration, shortlist audit and final evaluation
disjoint. The two audits have separate confidence levels.
"""
function audit_continuation_shortlists(policy, reports, targets; max_miss=0.1, confidence=0.95)
    policy isa ContinuationTriage ||
        throw(ArgumentError("expected a policy from fit_continuation_triage"))
    if reports isa NamedTuple
        reports, targets = (reports,), (targets,)
    end
    return ContinuationShortlistAudit(policy, reports, targets, max_miss, confidence)
end

_triage_ranking(audit::ContinuationShortlistAudit) = _triage_ranking(audit.policy)

function _triage_row!(buffers, audit::ContinuationShortlistAudit, report)
    choice, row = _triage_row!(buffers, audit.policy, report)
    if !audit.passed && choice.action === :shortlist
        empty!(buffers.selected)
        return (; action=:review, reason=:shortlist_rejected), row
    end
    return choice, row
end

"""
    plan_continuation_shortlist_audit(misses, pilot::ContinuationShortlistAudit; kwargs...)

Plan an independent follow-up audit from the previous audit's pre-veto display
counts. Default to its miss limit and audit confidence. The new miss budget
is explicit and the separate `pilot_confidence` defaults to 0.95.
"""
function plan_continuation_shortlist_audit(misses, pilot::ContinuationShortlistAudit;
        max_miss=pilot.max_miss, confidence=pilot.confidence, kwargs...)
    return plan_continuation_shortlist_audit(misses, pilot.shortlisted, pilot.count;
                                              max_miss, confidence, kwargs...)
end

"""
    continuation_shortlist_budget(questions, pilot::ContinuationShortlistAudit; kwargs...)

Budget a fresh sample using the previous audit's pre-veto display counts.
The audit confidence and miss limit default to the previous settings.
"""
function continuation_shortlist_budget(questions, pilot::ContinuationShortlistAudit;
        max_miss=pilot.max_miss, confidence=pilot.confidence, kwargs...)
    return continuation_shortlist_budget(questions, pilot.shortlisted, pilot.count;
                                         max_miss, confidence, kwargs...)
end
