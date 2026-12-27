"""
    ContinuationMarginAudit

Result of [`audit_continuation_margin`](@ref). Stores the fixed `fit`,
`confidence`, question `count`, `answered`, `errors`, observed `risk`,
one-sided `upper_risk`, `status` and `passed`. Both risks are `nothing`
when no audit question was answered.
"""
struct ContinuationMarginAudit
    fit::ContinuationMarginCalibration
    confidence::Float64
    count::Int
    answered::Int
    errors::Int
    risk::Union{Nothing,Float64}
    upper_risk::Union{Nothing,Float64}
    status::Symbol
    passed::Bool

    function ContinuationMarginAudit(fit::ContinuationMarginCalibration, reports, targets, confidence)
        c = _continuation_float(confidence, "confidence")
        0 < c < 1 || throw(ArgumentError("confidence must be in (0, 1)"))
        n = _continuation_evaluation_length(reports, targets)
        # The audit only needs counts. Validate every question, including
        # abstentions, without retaining predictions or labels.
        buffers = _continuation_margin_buffers()
        answered = errors = 0
        for i in 0:(n - 1)
            decision, _, correct = _continuation_margin_result!(
                buffers, fit, reports[begin + i], targets[begin + i])
            if decision.reason === :accepted
                answered += 1
                errors += !correct
            end
        end
        risk = iszero(answered) ? nothing : errors / answered
        upper = _margin_risk_upper(errors, answered, c)
        status = if isnothing(fit.min_margin)
            :no_threshold
        elseif iszero(answered)
            :no_answers
        elseif upper <= fit.max_risk
            :passed
        else
            :above_limit
        end
        return new(fit, c, n, answered, errors, risk, upper, status, status === :passed)
    end
end

"""
    audit_continuation_margin(fit, reports, targets; confidence=0.95)

Check one fixed [`fit_continuation_margin`](@ref) policy on independent
labeled questions. Use the same report and target format as
[`evaluate_continuation_margin`](@ref). The one-sided Clopper-Pearson bound
uses only answered audit questions and their errors. Confidence must be
strictly between zero and one.

Return a [`ContinuationMarginAudit`](@ref). The audit passes only with at
least one answer and an upper bound at most `fit.max_risk`. Status is
`:passed`, `:above_limit`, `:no_answers` or `:no_threshold`. Pass this audit
in place of the fit to [`apply_continuation_margin`](@ref) or
[`evaluate_continuation_margin`](@ref). If it failed, answers become
abstentions with reason `:audit_rejected`; other abstention reasons remain.

Fix the model, margin, risk limit and confidence before examining the audit
sample. The binomial bound assumes independent, identically distributed
examples with a fixed decision rule. It does not cover repeated selection
on the audit sample or distribution shift. Use a third, disjoint sample
for final evaluation. Callers must enforce these splits for raw reports.
"""
function audit_continuation_margin(fit, reports, targets; confidence=0.95)
    fit isa ContinuationMarginCalibration ||
        throw(ArgumentError("expected a calibration from fit_continuation_margin"))
    if reports isa NamedTuple
        reports, targets = (reports,), (targets,)
    end
    return ContinuationMarginAudit(fit, reports, targets, confidence)
end

_margin_calibration(audit::ContinuationMarginAudit) = audit.fit

function _checked_margin(audit::ContinuationMarginAudit, decision)
    (audit.passed || decision.reason !== :accepted) && return decision
    return (; best_index=nothing, decision.margin, reason=:audit_rejected)
end
