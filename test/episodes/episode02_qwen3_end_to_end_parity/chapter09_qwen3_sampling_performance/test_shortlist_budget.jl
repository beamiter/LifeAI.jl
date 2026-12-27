module ShortlistBudgetTests
using Test
using LifeAI: continuation_shortlist_budget as budget, plan_continuation_shortlist_audit as plan

@testset "Fixed budgets invert pilot planning at each threshold" begin
    examples = ((164, 27, nothing, 46, 1), (172, 28, nothing, 48, 1), (173, 29, 0, 48, 1),
                (200, 34, 0, 57, 1), (263, 45, 0, 76, 3), (264, 46, 1, 76, 3),
                (343, 61, 2, 100, 4), (500, 91, 4, 149, 8))
    for (n, k, m, observed_k, observed_m) in examples
        b = budget(n, 13, 40)
        @test b.questions == n && b.shortlists == k && b.miss_budget === m
        @test b.pilot_confidence == b.confidence == 0.95 && b.observed_rate == 13/40
        @test b.shortlist_rate ≈ 0.2041340957960025
        @test b.probability >= b.assurance
        observed = budget(n; shortlist_rate=13/40)
        @test b.observed_shortlists == observed.shortlists == observed_k
        @test b.observed_miss_budget == observed.miss_budget == observed_m
        if isnothing(m)
            @test b.status === :insufficient && isnothing(b.upper_miss)
            @test b.zero_miss_upper > b.max_miss
            @test plan(0, 13, 40; max_count=n).status === :limit
        else
            @test b.status === :ready && b.zero_miss_upper <= b.upper_miss <= b.max_miss
            @test plan(m, 13, 40; max_count=n).questions <= n
            @test plan(m + 1, 13, 40; max_count=n).status === :limit
        end
    end
    b = budget(264, 13, 40)
    @test b.probability ≈ 0.9018587854020783 rtol=1e-12
    @test b.upper_miss ≈ 0.09902431681989801
    @test budget(264, 13, 40; pilot_confidence=0.99).shortlists < b.shortlists
end

@testset "One-sided collection and audit cutoffs include exact equality" begin
    b = budget(3; shortlist_rate=0.5, assurance=0.875)
    @test b.probability == 0.875 && b.shortlists == 1 && b.status === :insufficient
    @test budget(3; shortlist_rate=0.5, assurance=nextfloat(0.875)).shortlists == 0
    b = budget(5; max_miss=0.5, confidence=0.8125)
    @test b.miss_budget == 1 && b.upper_miss == 0.5
    @test budget(5; max_miss=0.5, confidence=nextfloat(0.8125)).miss_budget == 0
    for n in (1, 128, 129, 10_000)
        b = budget(n; max_miss=1, assurance=1)
        @test b.miss_budget == b.shortlists == n && b.upper_miss == b.probability == 1
        @test budget(n; max_miss=b.zero_miss_upper).miss_budget == 0
        @test isnothing(budget(n; max_miss=prevfloat(b.zero_miss_upper)).miss_budget)
    end
    # Large counts must not require arrays of length n, even at the median.
    b = budget(1_000_000_000; shortlist_rate=0.5, assurance=0.5, max_miss=0.5, confidence=0.5)
    @test b.shortlists == 500_000_000 && b.miss_budget == 249_999_999
    @test b.upper_miss <= 0.5
    tiny = ldexp(1001.0, -1000)
    @test budget(1000; shortlist_rate=0.5, assurance=tiny).shortlists == 999
    @test budget(1000; shortlist_rate=0.5, assurance=nextfloat(tiny)).shortlists == 998
end

@testset "Decimal inputs on both sides of a rounded beta tail" begin
    # A Float64 incomplete beta can round the comparison either way. Compute
    # P(X >= 5) by summing only the five excluded masses as exact rationals.
    for (q, a, expected) in ((0.03611459540938138, 0.5, 4), (0.06101028574721981, 0.9, 5))
        p = Rational{BigInt}(q)
        mass = 1 - sum(binomial(129, i) * p^i * (1-p)^(129-i) for i in 0:4)
        @test (mass >= Rational{BigInt}(a)) == (expected == 5)
        args = (; shortlist_rate=q, assurance=a, max_miss=1)
        b = budget(129; args...)
        @test b.shortlists == expected
        @test plan(5; args..., max_count=129).status === (expected == 5 ? :ready : :limit)
        @test budget(129; max_miss=q, confidence=a).miss_budget == expected - 1
    end
end

@testset "Rare displays retain the first subnormal correction" begin
    # At least one display is strictly less likely than the union bound,
    # even when the difference is far smaller than one Float64 ulp.
    x = nextfloat(0.0)
    b = budget(4096; shortlist_rate=x, assurance=4096x, max_miss=1)
    @test b.status === :no_shortlists && b.shortlists == 0
    @test budget(4096; shortlist_rate=x, assurance=4095x, max_miss=1).shortlists == 1
    rate = 1.0010010010010011e-103
    a = 1.6616650016716751e-301
    b = budget(999; shortlist_rate=rate, assurance=a, max_miss=1)
    @test b.shortlists == 3 && b.probability >= a
    @test budget(999; shortlist_rate=rate, assurance=nextfloat(a, 2), max_miss=1).shortlists == 2
    pilot = budget(264, 1, 4096; pilot_confidence=0.5)
    q = BigFloat(pilot.shortlist_rate)
    @test (1 - q)^4096 >= 0.5 > (1 - BigFloat(nextfloat(pilot.shortlist_rate)))^4096
end

@testset "No positive counts and invalid inputs" begin
    for b in (budget(42, 0, 5), budget(100; shortlist_rate=0),
              budget(1000; shortlist_rate=prevfloat(1.0), assurance=1))
        @test b.status === :no_shortlists && b.shortlists == 0
        @test all(isnothing, (b.miss_budget, b.upper_miss, b.zero_miss_upper, b.probability))
    end
    @test budget(100; max_miss=0).status === :impossible
    @test budget(1; shortlist_rate=1e-300, assurance=1e-300).shortlists == 1
    for n in (true, 0, -1, 0.5, 1_000_000_001, big(10)^30)
        @test_throws ArgumentError budget(n)
    end
    for options in ((; shortlist_rate=-0.1), (; shortlist_rate=true), (; assurance=0),
                    (; assurance=NaN), (; confidence=1), (; max_miss=Inf))
        @test_throws ArgumentError budget(10; options...)
    end
    @test_throws ArgumentError budget(10, 11, 10)
    @test_throws ArgumentError budget(10, 1, 10; pilot_confidence=0)
end
end
