module ShortlistPlanningTests
using Test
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
end
