# The largest k with P(X >= k) >= target. The sentinels 0 and n+1 need
# no CDF evaluation. In particular, a tail rounded to one is not certainty.
function _shortlist_tail_count(n, rate, target)
    rate == 1 && return n
    (iszero(rate) || target == 1) && return 0
    lo, hi = 0, n + 1
    while hi - lo > 1
        mid = lo + (hi - lo) ÷ 2
        if last(_audit_binomial_tail(n, mid, rate, target))
            lo = mid
        else
            hi = mid
        end
    end
    return lo
end

# The audit inverts P(X >= misses+1). Check both sides of its integer
# boundary using the deployed endpoint, just as in forward planning.
function _shortlist_miss_budget(k, limit, confidence)
    limit == 1 && return k, 1.0
    upper(m) = _margin_risk_upper(m, k, confidence)
    # The caller has already verified that zero misses are acceptable.
    m = max(0, _shortlist_tail_count(k, limit, confidence) - 1)
    bound = upper(m)
    bound <= limit && upper(m + 1) > limit && return m, bound
    # Very near a cutoff the direct tail and the inverted endpoint may
    # disagree by a few ulps. Find the first rejected count in that case.
    rejected = _first_audit_count(i -> upper(i) > limit, 1, k)
    return rejected - 1, upper(rejected - 1)
end

"""
    continuation_shortlist_budget(questions; max_miss=0.1, confidence=0.95,
                                  shortlist_rate=1.0, assurance=0.9)
    continuation_shortlist_budget(questions, pilot_shortlisted, pilot_questions;
                                  pilot_confidence=0.95, kwargs...)

Invert [`plan_continuation_shortlist_audit`](@ref) for a fixed number of
fresh questions. Return the largest `shortlists` count attainable with
probability at least `assurance`, its actual collection `probability`, and
the largest `miss_budget` that passes the one-sided audit at that count.
`upper_miss` corresponds to this budget. `zero_miss_upper` shows what the
audit could establish with no misses at the same count.

A `:ready` result includes a nonnegative budget. `:insufficient` means even
zero misses at this count would fail. A zero risk limit is `:impossible`.
`:no_shortlists` means no positive count meets the assurance target. Unknown
values are `nothing`. With pilot counts, use the same one-sided lower bound
as the forward planner and also report `observed_shortlists` and
`observed_miss_budget` at the observed display rate.

Fix the policy before collecting independent, identically distributed pilot
and audit questions. The probability applies to collection, not passing.
Always run [`audit_continuation_shortlists`](@ref) once on the actual counts.
"""
function continuation_shortlist_budget(questions; max_miss=0.1, confidence=0.95,
                                        shortlist_rate=1.0, assurance=0.9)
    n = _planning_count(questions, "questions", 1)
    limit, c, rate, a = _shortlist_parameters(max_miss, confidence, shortlist_rate, assurance)
    k = _shortlist_tail_count(n, rate, a)
    probability = if k > 0
        rate == 1 ? 1.0 : first(_audit_binomial_tail(n, k, rate, a))
    end
    zero_miss_upper = _margin_risk_upper(0, k, c)
    status = if iszero(limit)
        :impossible
    elseif iszero(k)
        :no_shortlists
    elseif zero_miss_upper > limit
        :insufficient
    else
        :ready
    end
    miss_budget, upper_miss = status === :ready ?
        _shortlist_miss_budget(k, limit, c) : (nothing, nothing)
    return (; questions=n, max_miss=limit, confidence=c, shortlist_rate=rate, assurance=a,
            status, shortlists=k, probability, miss_budget, upper_miss, zero_miss_upper)
end

function continuation_shortlist_budget(questions, pilot_shortlisted, pilot_questions;
        pilot_confidence=0.95, max_miss=0.1, confidence=0.95, assurance=0.9)
    pilot = _shortlist_pilot(pilot_shortlisted, pilot_questions, pilot_confidence)
    budget(rate) = continuation_shortlist_budget(questions; shortlist_rate=rate, max_miss,
                                                 confidence, assurance)
    lower = budget(pilot.shortlist_rate)
    observed = budget(pilot.observed_rate)
    return (; lower..., pilot..., observed_shortlists=observed.shortlists,
            observed_miss_budget=observed.miss_budget)
end
