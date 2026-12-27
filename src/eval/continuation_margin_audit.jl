using SpecialFunctions: beta_inc, logbeta

# For a vanishingly small confidence level the beta CDF itself can
# underflow. Sum P(X >= k) relative to its first term in the decreasing
# tail and compare in log space. At x >= k/n the tail is at least 1/2.
function _margin_log_tail(n, k, x)
    x >= k / n && return log(0.5)
    logmass = k * log(x) + (n - k) * log1p(-x) - log(k) - logbeta(k, n - k + 1)
    odds = x / (1 - x)
    term = total = 1.0
    for i in k:(n - 1)
        term *= (n - i) / (i + 1) * odds
        total + term == total && break
        total += term
    end
    return logmass + log(total)
end

function _margin_bound_reached(n, k, x, confidence)
    # Leave headroom for intermediate underflow before the subnormal range.
    if confidence < 1e-280
        return _margin_log_tail(n, k, x) >= log(confidence)
    end
    p, q = beta_inc(k, n - k + 1, x)
    isfinite(p) && isfinite(q) || error("nonfinite binomial tail")
    return confidence <= 0.5 ? p >= confidence : q <= 1 - confidence
end

# One-sided Clopper-Pearson upper endpoint, conditional on answering.
# Invert I_x(errors + 1, answered - errors) = confidence. Use the
# smaller tail directly so confidence close to 0 or 1 stays resolvable.
function _margin_risk_upper(errors::Int, answered::Int, confidence::Float64)
    answered == 0 && return nothing
    errors == answered && return 1.0
    answered == 1 && return confidence
    if errors == 0
        return max(nextfloat(0.0), -expm1(log1p(-confidence) / answered))
    end
    errors == answered - 1 && return exp(log(confidence) / answered)

    # A symmetric beta distribution has median exactly 1/2. Rounding
    # at this point could otherwise reverse a decision at equality.
    confidence == 0.5 && errors + 1 == answered - errors && return 0.5
    lo, hi = 0.0, 1.0
    while nextfloat(lo) < hi
        mid = lo + (hi - lo) / 2
        if _margin_bound_reached(answered, errors + 1, mid, confidence)
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end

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
        answered = errors = 0
        for i in 0:(n - 1)
            row = _continuation_margin_result(fit, reports[begin + i], targets[begin + i])
            if row.reason === :accepted
                answered += 1
                errors += !row.correct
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
