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
    limit = _continuation_float(max_miss, "max_miss")
    0 <= limit <= 1 || throw(ArgumentError("max_miss must be in [0, 1]"))
    c = _continuation_float(confidence, "confidence")
    0 < c < 1 || throw(ArgumentError("confidence must be in (0, 1)"))
    rate = _continuation_float(shortlist_rate, "shortlist_rate")
    0 <= rate <= 1 || throw(ArgumentError("shortlist_rate must be in [0, 1]"))
    a = _continuation_float(assurance, "assurance")
    0 < a <= 1 || throw(ArgumentError("assurance must be in (0, 1]"))

    result(status, required_shortlists=nothing, upper_miss=nothing, questions=nothing, probability=nothing) =
        (; misses=m, max_miss=limit, confidence=c, shortlist_rate=rate, assurance=a, max_count=cap,
           status, required_shortlists, upper_miss, questions, probability)
    iszero(limit) && return result(:impossible)
    # Invert the very same endpoint used by the audit, including equality.
    k = _first_audit_count(max(1, m), cap) do n
        _margin_risk_upper(m, n, c) <= limit
    end
    isnothing(k) && return result(:limit)
    upper = _margin_risk_upper(m, k, c)
    iszero(rate) && return result(:no_shortlists, k, upper)
    rate == 1 && return result(:ready, k, upper, k, 1.0)
    a == 1 && return result(:unattainable, k, upper)
    questions = _first_audit_count(k, cap) do n
        last(_audit_binomial_tail(n, k, rate, a))
    end
    isnothing(questions) && return result(:limit, k, upper)
    p, _ = _audit_binomial_tail(questions, k, rate, a)
    return result(:ready, k, upper, questions, p)
end
