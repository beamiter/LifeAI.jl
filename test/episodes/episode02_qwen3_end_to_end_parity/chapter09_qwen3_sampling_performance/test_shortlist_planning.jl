module ShortlistPlanningTests
using Test
import LifeAI
using LifeAI: plan_continuation_shortlist_audit as plan, audit_continuation_shortlists,
              fit_continuation_margin, audit_continuation_margin, fit_continuation_triage

@testset "Predicted sample sizes agree with the deployed shortlist audit" begin
    report(xs...) = (; ranking=:sum, results=[(; token_ids=[i], logprob=x)
                                               for (i, x) in enumerate(xs)])
    fit = fit_continuation_margin(report(-2, 0), 2)
    answers = audit_continuation_margin(fit, fill(report(-3, 0), 12), fill(2, 12))
    policy = fit_continuation_triage(answers, report(-7, -1, -7, 0), 2; coverage=0.5)
    hint, other = report(-8, -1, -8, 0), report(-9, -1.5, -9, 0)
    for (m, needed, total) in ((0, 29, 107), (1, 46, 164), (2, 61, 213), (3, 76, 263))
        p = plan(m; shortlist_rate=13/40)
        @test p.status === :ready && p.questions == total && p.required_shortlists == needed
        @test p.probability >= p.assurance && p.upper_miss <= p.max_miss
        @test plan(m).questions == needed
        @test plan(m).probability == 1
        for n in (needed - 1, needed)
            rows = [fill(hint, n); fill(other, total - n)]
            targets = [fill(1, m); fill(2, total - m)]
            audit = audit_continuation_shortlists(policy, rows, targets)
            @test audit.shortlisted == n && audit.misses == m
            @test audit.passed == (n == needed)
            n == needed && @test audit.upper_miss == p.upper_miss
        end
    end
end

@testset "Collection targets include exact equality without accepting the next float" begin
    # k is forced by the miss budget with a unit miss limit. Exercise both
    # tails and the single-success case where exp(3*log(0.5)) exceeds 1/8.
    for (k, rate, target, total) in ((1, 0.5, 0.875, 3), (2, 0.5, 0.8125, 5),
                                    (4, 0.5, 0.1875, 5), (2, 15/16, (15/16)^2, 2),
                                    (1, 1e-300, 1e-300, 1))
        args = (; max_miss=1, shortlist_rate=rate, max_count=total)
        p = plan(k; args..., assurance=target)
        @test p.questions == total && p.probability == target
        @test plan(k; args..., assurance=nextfloat(target)).status === :limit
    end
    # With probability 1/2, P(X >= n-1) = (n+1) / 2^n exactly.
    for n in (200, 256, 1000)
        target = ldexp(Float64(n + 1), -n)
        args = (; max_miss=1, shortlist_rate=0.5, max_count=n)
        @test plan(n - 1; args..., assurance=target).questions == n
        @test plan(n - 1; args..., assurance=nextfloat(target)).status === :limit
        @test plan(n - 2; max_miss=0.5, confidence=target).required_shortlists == n
    end
    # The same exact boundary also occurs when inverting the audit itself.
    @test plan(1; max_miss=0.5, confidence=0.8125).required_shortlists == 5
    @test plan(1; max_miss=0.5, confidence=nextfloat(0.8125)).required_shortlists == 6
    @test plan(0; max_miss=1, shortlist_rate=0.5, assurance=prevfloat(1.0)).questions == 53
    @test plan(0; max_miss=1, shortlist_rate=1e-300, assurance=nextfloat(1e-300)).questions == 2
end

@testset "Impossible, capped and invalid studies" begin
    @test plan(0; max_miss=0).status === :impossible
    @test plan(0; shortlist_rate=0).status === :no_shortlists
    @test plan(0; assurance=1, shortlist_rate=prevfloat(1.0)).status === :unattainable
    @test plan(0; assurance=1, shortlist_rate=1).questions == 29
    @test plan(2; max_count=1).status === :limit
    @test plan(1_000_000_000; max_count=1_000_000_000, max_miss=1).questions == 1_000_000_000
    @test plan(0; shortlist_rate=1e-12, max_count=1_000_000_000).status === :limit
    for p in (plan(0; max_miss=0), plan(1; max_count=45))
        @test isnothing(p.required_shortlists) && isnothing(p.upper_miss)
        @test isnothing(p.questions) && isnothing(p.probability)
    end
    for p in (plan(1; shortlist_rate=0), plan(1; shortlist_rate=0.325, max_count=163))
        @test p.required_shortlists == 46 && p.upper_miss <= 0.1
        @test isnothing(p.questions) && isnothing(p.probability)
    end
    for x in (true, -1, 1.5, 1_000_000_001, big(2)^100, nothing)
        @test_throws ArgumentError plan(x)
        @test_throws ArgumentError plan(1; max_count=x)
    end
    @test_throws ArgumentError plan(0; max_count=0)
    for x in (false, Inf, NaN, -1, nextfloat(1.0), "1", nothing)
        @test_throws ArgumentError plan(0; max_miss=x)
        @test_throws ArgumentError plan(0; confidence=x)
        @test_throws ArgumentError plan(0; shortlist_rate=x)
        @test_throws ArgumentError plan(0; assurance=x)
    end
    @test_throws ArgumentError plan(0; assurance=0)
    @test_throws ArgumentError plan(0; confidence=0)
    @test_throws ArgumentError plan(0; confidence=1)
end

@testset "Counts follow the deployed bound even within an ulp" begin
    for (n, m, c) in ((270, 6, 0.8), (10004, 1, 0.8), (1041, 1, 0.9), (168, 1, 0.1))
        upper = LifeAI._margin_risk_upper(m, n, c)
        for limit in (prevfloat(upper), upper, nextfloat(upper))
            p = plan(m; confidence=c, max_miss=limit, max_count=n)
            @test p.status === (limit < upper ? :limit : :ready)
            if p.status === :ready
                @test p.required_shortlists == n && p.upper_miss == upper
            end
        end
    end
end

@testset "Use an independent pilot to budget fresh questions" begin
    for (m, direct, conservative) in ((0, 107, 173), (1, 164, 264), (2, 213, 343), (3, 263, 422))
        p = plan(m, 13, 40)
        @test (p.pilot_shortlisted, p.pilot_questions, p.pilot_confidence) == (13, 40, 0.95)
        @test p.shortlist_rate ≈ 0.2041340957960025 rtol=1e-13
        @test p.observed_rate == 13/40 && p.observed_questions == direct
        @test p.status === :ready && p.questions == conservative
        @test p.required_shortlists == plan(m).required_shortlists
        @test p.probability >= p.assurance
        @test p.probability == plan(m; shortlist_rate=p.shortlist_rate).probability
        limited = plan(m, 13, 40; max_count=conservative - 1)
        @test limited.status === :limit && isnothing(limited.questions)
        @test limited.observed_questions == direct
    end
    @test isnothing(plan(1, 13, 40; max_count=45).observed_questions)
    @test plan(1, 0, 40).status === :no_shortlists
    @test plan(1, 0, 40).shortlist_rate == 0.0
    @test plan(1, 40, 40).shortlist_rate ≈ 0.05^(1/40)
    all_shown = plan(1, 40, 40; assurance=1)
    @test all_shown.status === :unattainable && all_shown.observed_questions == 46
    @test plan(1, 130, 400).questions < plan(1, 13, 40).questions
    @test plan(1, 13, 40; pilot_confidence=0.99).questions > 264
    @test plan(1, 13, 40; max_miss=0).status === :impossible
    for (shown, total) in ((true, 2), (1, false), (0, 0), (-1, 5), (6, 5), (1.0, 5),
                           (0, 1_000_000_001), (big(2)^100, 5))
        @test_throws ArgumentError plan(1, shown, total)
    end
    for c in (nothing, true, 0, 1, -1, Inf, NaN, "0.9")
        @test_throws ArgumentError plan(1, 13, 40; pilot_confidence=c)
    end
end

@testset "Pilot lower bound preserves exact cutoffs and rare displays" begin
    # At q=1/2, P(X < shown) equals each supplied confidence exactly.
    for (shown, total, c) in ((1, 1, 0.5), (1, 3, 0.125), (3, 3, 0.875), (2, 5, 0.1875))
        p = plan(0, shown, total; pilot_confidence=c, max_miss=1, assurance=0.875)
        @test p.shortlist_rate == 0.5 && p.questions == 3
        harder = plan(0, shown, total; pilot_confidence=nextfloat(c), max_miss=1, assurance=0.875)
        @test harder.shortlist_rate < 0.5 && harder.questions == 4
    end
    # One observed display can have a positive bound smaller than eps(1.0).
    c = prevfloat(1.0)
    rare = plan(0, 1, 1_000_000_000; pilot_confidence=c)
    @test rare.status === :limit
    @test rare.shortlist_rate ≈ -expm1(log(c) / 1_000_000_000) rtol=1e-14
    tiny = plan(0, 1, 1_000_000_000; pilot_confidence=nextfloat(0.0))
    @test tiny.shortlist_rate ≈ -expm1(log(nextfloat(0.0)) / 1_000_000_000) rtol=1e-12
end

@testset "Pilot and audit decisions bracket exact dyadic tails" begin
    # Count all outcomes directly, independently of the incomplete beta
    # function and the bounded modal recurrence. Compare adjacent Float64s.
    function tail(n, k, x)
        r = Rational{BigInt}(x)
        a, b = numerator(r), denominator(r)
        mass = sum(i -> binomial(big(n), i) * a^i * (b - a)^(n - i), k:n)
        return mass // b^n
    end
    for (n, k, x) in ((32, 1, 0.5), (128, 12, 0.1), (160, 93, 0.6),
                      (257, 245, 0.95), (4096, 4095, 0.9995))
        exact = tail(n, k, x)
        for complement in (false, true)
            value = complement ? 1 - exact : exact
            mid = Float64(value)
            for c in (prevfloat(mid), mid, nextfloat(mid))
                expected = value >= Rational{BigInt}(c)
                @test LifeAI._audit_binomial_pass(n, k, x, c; complement) == expected
                @test LifeAI._audit_binomial_tail(n, k, x, c; complement) == (mid, expected)
            end
        end
    end
    for (n, k) in ((80, 1), (128, 53), (200, 197))
        result = plan(0, k, n; max_miss=1)
        rate = result.shortlist_rate
        c = Rational{BigInt}(result.pilot_confidence)
        @test 1 - tail(n, k, nextfloat(rate)) < c <= 1 - tail(n, k, rate)
        limit = LifeAI._margin_risk_upper(k - 1, n, result.pilot_confidence)
        @test tail(n, k, prevfloat(limit)) < c <= tail(n, k, limit)
    end
end
end
