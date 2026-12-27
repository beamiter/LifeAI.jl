# First true integer in a monotone predicate. Grow the bracket from the
# smallest feasible count so a large search cap is cheap for small studies.
function _first_audit_count(accept, lower, cap)
    lower > cap && return nothing
    hi = lower
    lo = lower - 1
    while !accept(hi)
        hi == cap && return nothing
        lo = hi
        hi = min(2 * hi, cap)
    end
    while hi - lo > 1
        mid = lo + (hi - lo) ÷ 2
        if accept(mid)
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end

function _planning_count(x, name, lower)
    x isa Integer && !(x isa Bool) && lower <= x <= 1_000_000_000 ||
        throw(ArgumentError("$name must be an integer in [$lower, 1000000000]"))
    return Int(x)
end

function _shortlist_parameters(max_miss, confidence, shortlist_rate, assurance)
    limit = _continuation_float(max_miss, "max_miss")
    0 <= limit <= 1 || throw(ArgumentError("max_miss must be in [0, 1]"))
    c = _continuation_float(confidence, "confidence")
    0 < c < 1 || throw(ArgumentError("confidence must be in (0, 1)"))
    rate = _continuation_float(shortlist_rate, "shortlist_rate")
    0 <= rate <= 1 || throw(ArgumentError("shortlist_rate must be in [0, 1]"))
    a = _continuation_float(assurance, "assurance")
    0 < a <= 1 || throw(ArgumentError("assurance must be in (0, 1]"))
    return limit, c, rate, a
end

# At a fixed limit the audit passes iff P(X > misses) >= confidence.
# Check one tail per trial instead of solving a new quantile at each n.
# Recheck the final boundary with the actual audit. Numerical beta tails
# can fluctuate by a few ulps near the root for large samples.
function _required_shortlists(misses, limit, confidence, cap)
    lower = max(1, misses)
    lower > cap && return nothing, nothing
    upper(n) = _margin_risk_upper(misses, n, confidence)
    limit == 1 && return lower, upper(lower)
    k = _first_audit_count(lower, cap) do n
        n > misses && last(_audit_binomial_tail(n, misses + 1, limit, confidence))
    end
    if isnothing(k)
        upper(cap) > limit && return nothing, nothing
    else
        bound = upper(k)
        bound <= limit && (k == lower || upper(k - 1) > limit) && return k, bound
    end
    # In case of conflicting rounding decisions, keep the audit authoritative.
    k = _first_audit_count(n -> upper(n) <= limit, lower, cap)
    return k, isnothing(k) ? nothing : upper(k)
end

function _shortlist_collection(k, rate, assurance, cap)
    iszero(rate) && return (:no_shortlists, nothing, nothing)
    rate == 1 && return (:ready, k, 1.0)
    assurance == 1 && return (:unattainable, nothing, nothing)
    questions = _first_audit_count(k, cap) do n
        last(_audit_binomial_tail(n, k, rate, assurance))
    end
    isnothing(questions) && return (:limit, nothing, nothing)
    probability, _ = _audit_binomial_tail(questions, k, rate, assurance)
    return (:ready, questions, probability)
end

"""
    plan_continuation_shortlist_audit(misses; max_miss=0.1, confidence=0.95,
                                     shortlist_rate=1.0, assurance=0.9, max_count=1_000_000)

Plan a fixed-size [`audit_continuation_shortlists`](@ref) before collecting
its labels. For a nonnegative `misses` budget, find the fewest displayed
`required_shortlists` for which the audit's one-sided `upper_miss` is at most
`max_miss` at the given `confidence`. Then find the smallest number of
`questions` with probability at least `assurance` of collecting that many
hints. This assumes independent questions and a fixed, known probability
`shortlist_rate` of displaying a hint per question. The default rate of 1
counts eligible hints directly.

The returned named tuple includes the inputs and `status`. A `:ready` plan
reports the achieved collection `probability`. Passing the audit also depends
on the actual misses. Unavailable results are `nothing`. A zero miss limit is
`:impossible`. A zero display rate gives `:no_shortlists`. Requiring certainty
at a rate below one is `:unattainable`. A search that exceeds `max_count`
at either step gives `:limit`. Counts are bounded by 1,000,000,000.

Use a separate pilot to choose a plausible rate. Fix the sample size and
policy in advance. On the new sample, audit the actual number of hints
and misses once, even when fewer hints are displayed than planned.
"""
function plan_continuation_shortlist_audit(misses; max_miss=0.1, confidence=0.95,
                                          shortlist_rate=1.0, assurance=0.9, max_count=1_000_000)
    m = _planning_count(misses, "misses", 0)
    cap = _planning_count(max_count, "max_count", 1)
    limit, c, rate, a = _shortlist_parameters(max_miss, confidence, shortlist_rate, assurance)

    result(status, required_shortlists=nothing, upper_miss=nothing, questions=nothing, probability=nothing) =
        (; misses=m, max_miss=limit, confidence=c, shortlist_rate=rate, assurance=a, max_count=cap,
           status, required_shortlists, upper_miss, questions, probability)
    iszero(limit) && return result(:impossible)
    k, upper = _required_shortlists(m, limit, c, cap)
    isnothing(k) && return result(:limit)
    status, questions, probability = _shortlist_collection(k, rate, a, cap)
    return result(status, k, upper, questions, probability)
end

# One-sided Clopper-Pearson lower endpoint. Invert P(X < shown) directly
# instead of subtracting a failure-rate bound that may round to one.
function _shortlist_rate_lower(shown, total, confidence)
    iszero(shown) && return 0.0
    lo, hi = 0.0, 1.0
    while nextfloat(lo) < hi
        mid = lo + (hi - lo) / 2
        if last(_audit_binomial_tail(total, shown, mid, confidence; complement=true))
            lo = mid
        else
            hi = mid
        end
    end
    return lo
end

function _shortlist_pilot(pilot_shortlisted, pilot_questions, pilot_confidence)
    shown = _planning_count(pilot_shortlisted, "pilot_shortlisted", 0)
    total = _planning_count(pilot_questions, "pilot_questions", 1)
    shown <= total || throw(ArgumentError("pilot_shortlisted cannot exceed pilot_questions"))
    c = _continuation_float(pilot_confidence, "pilot_confidence")
    0 < c < 1 || throw(ArgumentError("pilot_confidence must be in (0, 1)"))
    rate = _shortlist_rate_lower(shown, total, c)
    return (; pilot_shortlisted=shown, pilot_questions=total, pilot_confidence=c,
            observed_rate=shown / total, shortlist_rate=rate)
end

"""
    plan_continuation_shortlist_audit(misses, pilot_shortlisted, pilot_questions;
        pilot_confidence=0.95, max_miss=0.1, confidence=0.95, assurance=0.9, max_count=1_000_000)

Use the one-sided Clopper-Pearson **lower** bound on a pilot's display rate
as the planning `shortlist_rate`. The pilot counts displayed hints among all
pilot questions before any audit veto.

In addition to the fixed-rate fields, return the pilot counts, `pilot_confidence`,
the `observed_rate` and the corresponding plug-in `observed_questions` for
comparison. Zero displays give no positive lower bound. Even a pilot with
all hints displayed has a lower bound below one.

Fix the policy independently of the pilot. Use fresh, independent questions
from the same distribution for the audit. The pilot confidence concerns the
display rate, `assurance` concerns collecting enough hints at the bound, and
`confidence` concerns the final miss-rate audit. None predicts a pass.
"""
function plan_continuation_shortlist_audit(misses, pilot_shortlisted, pilot_questions;
        pilot_confidence=0.95, max_miss=0.1, confidence=0.95, assurance=0.9, max_count=1_000_000)
    pilot = _shortlist_pilot(pilot_shortlisted, pilot_questions, pilot_confidence)
    plan = plan_continuation_shortlist_audit(misses; shortlist_rate=pilot.shortlist_rate, max_miss,
                                              confidence, assurance, max_count)
    observed_questions = if !isnothing(plan.required_shortlists)
        _shortlist_collection(plan.required_shortlists, pilot.observed_rate, plan.assurance, plan.max_count)[2]
    end
    return (; plan..., pilot..., observed_questions)
end
