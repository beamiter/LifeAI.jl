using SpecialFunctions: beta_inc, logbeta

# Shared by scoring, auditing and the lightweight, offline planning CLI.
function _continuation_float(value, name)
    value isa Real && !(value isa Bool) || throw(ArgumentError("$name must be a real number"))
    x = try
        Float64(value)
    catch err
        err isa Union{InexactError,OverflowError,DomainError,MethodError} || rethrow()
        throw(ArgumentError("$name must be convertible to Float64"))
    end
    isfinite(x) || throw(ArgumentError("$name must be finite at Float64 precision"))
    return x
end

# For a vanishingly small confidence level the beta CDF itself can
# underflow. Sum P(X >= k) relative to its first term in the decreasing
# tail and compare in log space. At x >= k/n the tail is at least 1/2.
function _margin_log_tail(n, k, x; complement=false)
    # For X < k, count failures instead. Keep x intact when 1 - x would
    # lose precision, especially for a rare display on a large pilot.
    if complement
        k = n - k + 1
        1 - x >= k / n && return log(0.5)
        logx, logother, odds = log1p(-x), log(x), (1 - x) / x
    else
        x >= k / n && return log(0.5)
        logx, logother, odds = log(x), log1p(-x), x / (1 - x)
    end
    logmass = k * logx + (n - k) * logother - log(k) - logbeta(k, n - k + 1)
    term = total = 1.0
    for i in k:(n - 1)
        term *= (n - i) / (i + 1) * odds
        total + term == total && break
        total += term
    end
    return logmass + log(total)
end

# For successive mass ratios r_i, return the product and the sum of
# prefix products on [lo, hi] with a common denominator. Joining halves
# avoids a full-width BigInt division per term near the middle of the CDF.
function _audit_mass_ratios(n, u, v, lo, hi)
    if lo == hi
        numerator = (n - lo + 1) * u
        return numerator, numerator, lo * v
    end
    mid = (lo + hi) ÷ 2
    left, a, b = _audit_mass_ratios(n, u, v, lo, mid)
    right, c, d = _audit_mass_ratios(n, u, v, mid + 1, hi)
    return left * right, a * d + left * c, b * d
end

# Float64 rates are dyadic. Sum the shorter side of the distribution
# with a shared integer denominator, then compare without rounding.
function _exact_audit_tail(n, k, rate::Rational{BigInt})
    a, b = numerator(rate), denominator(rate)
    lower = k <= n - k + 1
    u, v = lower ? (a, b - a) : (b - a, a)
    last_index = min(k - 1, n - k)
    total = v^n
    if last_index > 0 && !iszero(v)
        _, partial, scale = _audit_mass_ratios(n, u, v, 1, last_index)
        total += div(total * partial, scale)
    end
    mass = total // b^n
    return lower ? 1 - mass : mass
end

# For n*x < 1 the inclusion-exclusion series for P(X >= k) has decreasing
# terms C(n,i) C(i-1,k-1) x^i with alternating signs. Consecutive sums
# bracket the true tail. This avoids raising a subnormal rate to power n.
function _rare_audit_tail(n, k, rate, target, complement)
    term = binomial(big(n), k) * rate^k
    partial = term
    for i in k:(n - 1)
        term *= -rate * ((n - i) * i) / ((i + 1) * (i - k + 1))
        next = partial + term
        left, right = complement ? (1 - partial, 1 - next) : (partial, next)
        if (left >= target) == (right >= target) && Float64(left) == Float64(right)
            return Float64(left), left >= target
        end
        partial = next
    end
    value = complement ? 1 - partial : partial
    return Float64(value), value >= target
end

const _EXACT_AUDIT_ROWS = 4096
const _EXACT_AUDIT_BITS = 262_144

# For decisions alone, bound a binomial tail with small integers before
# constructing the full dyadic probability. Scale the modal mass to 2^96.
# Moving outwards, every consecutive mass ratio u/v is at most one, so
# rounding down once per step loses less than j units after j steps.
# For n <= 4096 and at most 64 fractional bits, u and v are below 2^76.
# Long division in two 48-bit limbs keeps both intermediates below 2^125.
@inline function _audit_scaled_step(term, u, v)
    high, low = term >> 48, term & ((UInt128(1) << 48) - 1)
    quotient, remainder = divrem(high * u, v)
    return (quotient << 48) + (((remainder << 48) + low * u) ÷ v)
end

function _audit_tail_decision(n, k, rate, bits, goal, complement)
    a = UInt128(numerator(rate))
    b = (UInt128(1) << bits) - a
    mode = Int(((n + 1) * a) >> bits)
    unit = UInt128(1) << 96
    total = unit
    above = mode >= k ? unit : zero(unit)
    term = unit
    for i in mode:-1:1
        term = _audit_scaled_step(term, i * b, (n - i + 1) * a)
        iszero(term) && break
        total += term
        i > k && (above += term)
    end
    term = unit
    for i in mode:(n - 1)
        term = _audit_scaled_step(term, (n - i) * a, (i + 1) * b)
        iszero(term) && break
        total += term
        i + 1 >= k && (above += term)
    end
    # The accumulated error on either side is bounded by 1+...+n,
    # including terms skipped after reaching zero. Put all that error
    # first outside and then inside the requested event. Fall back if
    # these two rational bounds disagree at the exact confidence cutoff.
    error_bound = n * (n + 1) ÷ 2
    selected = complement ? total - above : above
    cutoff = BigInt(total + error_bound) * numerator(goal)
    BigInt(selected) * denominator(goal) >= cutoff && return true
    BigInt(selected + error_bound) * denominator(goal) < cutoff && return false
    return nothing
end

# Return P(Binomial(n, x) >= k), or P(X < k) for a pilot lower bound,
# and compare to the target on the smaller tail, including equality.
_audit_binomial_tail(n, k, x, target; complement=false) =
    _audit_binomial_test(n, k, x, target, complement, false)

_audit_binomial_pass(n, k, x, target; complement=false) =
    last(_audit_binomial_test(n, k, x, target, complement, true))

function _audit_binomial_test(n, k, x, target, complement, decision_only)
    p, q = if n == 1
        (x, 1 - x)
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
    if complement
        p, q = q, p
    end
    value, limit = target <= 0.5 ? (p, target) : (q, 1 - target)
    # Near a boundary, recompute rather than accepting within a tolerance.
    # Bound both the number of terms and the bit length of the denominator.
    # This includes every Float64 up to 128 rows and 64-bit dyadics up to 4096.
    if n <= _EXACT_AUDIT_ROWS && abs(value - limit) <= max(256 * eps(limit), 1e-12 * limit)
        rate = Rational{BigInt}(x)
        bits = ndigits(denominator(rate); base=2) - 1
        goal = Rational{BigInt}(target)
        if decision_only && n <= 4096 && bits <= 64 && 0 < x < 1
            passed = _audit_tail_decision(n, k, rate, bits, goal, complement)
            isnothing(passed) || return p, passed
        end
        if n * bits > _EXACT_AUDIT_BITS
            # More than 64 fractional bits in a Float64 implies x < 2^-12.
            # Then n*x < 1 and P(X >= k) <= 1/k!, below every positive
            # Float64 for k >= 180, even before rounding to nearest.
            k >= 180 && return complement ? (1.0, true) : (0.0, false)
            return _rare_audit_tail(n, k, rate, goal, complement)
        end
        exact = _exact_audit_tail(n, k, rate)
        complement && (exact = 1 - exact)
        return Float64(exact), exact >= goal
    end
    if target < 1e-280 && p < 1e-280 && (complement || k > 1)
        logp = _margin_log_tail(n, k, x; complement)
        probability = exp(logp)
        return probability, probability >= target && logp >= log(target)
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
    if answered > _EXACT_AUDIT_ROWS && errors == 0
        return max(nextfloat(0.0), -expm1(log1p(-confidence) / answered))
    end
    answered > _EXACT_AUDIT_ROWS && errors == answered - 1 && return exp(log(confidence) / answered)

    # A symmetric beta distribution has median exactly 1/2. Rounding
    # at this point could otherwise reverse a decision at equality.
    confidence == 0.5 && errors + 1 == answered - errors && return 0.5
    lo, hi = 0.0, 1.0
    while nextfloat(lo) < hi
        mid = lo + (hi - lo) / 2
        if _audit_binomial_pass(answered, errors + 1, mid, confidence)
            hi = mid
        else
            lo = mid
        end
    end
    return hi
end
