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

# Float64 rates are dyadic. Sum the shorter side of the distribution
# with a shared integer denominator, then compare without rounding.
function _exact_audit_tail(n, k, rate::Rational{BigInt})
    a, b = numerator(rate), denominator(rate)
    lower = k <= n - k + 1
    u, v = lower ? (a, b - a) : (b - a, a)
    term = total = v^n
    for i in 1:min(k - 1, n - k)
        term = div(term * (n - i + 1) * u, i * v)
        total += term
    end
    mass = total // b^n
    return lower ? 1 - mass : mass
end

const _SMALL_AUDIT = 128

# Return P(Binomial(n, x) >= k) and compare it to the target using the
# smaller tail. Both the audit and its prospective plan include equality.
function _audit_binomial_tail(n, k, x, target)
    p, q = if n == 1
        return x, x >= target
    elseif x == 0.5 && k == n - k + 1
        return 0.5, 0.5 >= target
    elseif k == 1
        lognone = n * log1p(-x)
        (-expm1(lognone), exp(lognone))
    elseif k == n
        (x^n, -expm1(n * log(x)))
    else
        beta_inc(k, n - k + 1, x)
    end
    isfinite(p) && isfinite(q) || error("nonfinite binomial tail")
    value, limit = target <= 0.5 ? (p, target) : (q, 1 - target)
    # Near a boundary, recompute rather than accepting within a tolerance.
    # For larger n, only expand compact dyadics (at most 4096 fraction bits).
    if n <= 4096 && abs(value - limit) <= max(256 * eps(limit), 1e-12 * limit)
        rate = Rational{BigInt}(x)
        bits = ndigits(denominator(rate); base=2) - 1
        if n <= _SMALL_AUDIT || n * bits <= 4096
            exact = _exact_audit_tail(n, k, rate)
            return Float64(exact), exact >= Rational{BigInt}(target)
        end
    end
    if target < 1e-280 && p < 1e-280 && k > 1
        logp = _margin_log_tail(n, k, x)
        return exp(logp), logp >= log(target)
    end
    return p, target <= 0.5 ? p >= target : q <= 1 - target
end

# One-sided Clopper-Pearson upper endpoint, conditional on answering.
# Invert I_x(errors + 1, answered - errors) = confidence. Use the
# smaller tail directly so confidence close to 0 or 1 stays resolvable.
function _margin_risk_upper(errors::Int, answered::Int, confidence::Float64)
    answered == 0 && return nothing
    errors == answered && return 1.0
    answered == 1 && return confidence
    if answered > _SMALL_AUDIT && errors == 0
        return max(nextfloat(0.0), -expm1(log1p(-confidence) / answered))
    end
    answered > _SMALL_AUDIT && errors == answered - 1 && return exp(log(confidence) / answered)

    # A symmetric beta distribution has median exactly 1/2. Rounding
    # at this point could otherwise reverse a decision at equality.
    confidence == 0.5 && errors + 1 == answered - errors && return 0.5
    lo, hi = 0.0, 1.0
    while nextfloat(lo) < hi
        mid = lo + (hi - lo) / 2
        if last(_audit_binomial_tail(answered, errors + 1, mid, confidence))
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
