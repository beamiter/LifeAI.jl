# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter217ShortlistPlanning
using Test
import LifeAI: plan_continuation_shortlist_audit

# P(Bin(n, p) >= k) by exact integer counts for the dyadic test grid.
function tail(n, k, p)
    n < k && return 0 // 1
    a, b = big(numerator(p)), big(denominator(p))
    below = sum(i -> binomial(big(n), i) * a^i * (b - a)^(n - i), 0:(k - 1))
    return 1 - below // b^n
end

@testset "Both shortlist planning counts are minimal" begin
    audit = ((1 // 8, 15 // 16), (1 // 4, 3 // 4), (1 // 2, 1 // 2))
    sampling = ((1 // 4, 7 // 8), (1 // 2, 1 // 2), (3 // 4, 15 // 16))
    for m in (0, 1, 3, 7), (limit, confidence) in audit, (rate, assurance) in sampling
        plan = cap -> plan_continuation_shortlist_audit(m; max_miss=Float64(limit),
            confidence=Float64(confidence), shortlist_rate=Float64(rate),
            assurance=Float64(assurance), max_count=cap)
        result = plan(500)
        @test result.status === :ready
        n, total = result.required_shortlists, result.questions

        # At the miss limit, the upper endpoint fits iff P(X > m) >= confidence.
        # At the display rate, collecting exactly n shortlists is sufficient.
        @test tail(n - 1, m + 1, limit) < confidence <= tail(n, m + 1, limit)
        @test tail(total - 1, n, rate) < assurance <= tail(total, n, rate)
        @test result.probability ≈ Float64(tail(total, n, rate)) atol=1e-12 rtol=0
        u = BigFloat(result.upper_miss)
        @test 0 < u <= limit
        cdf = sum(i -> binomial(big(n), i) * u^i * (1 - u)^(n - i), 0:m)
        @test cdf ≈ 1 - confidence atol=1e-12 rtol=0

        # For fair coins and a 50% target both exact equalities must pass.
        if limit == confidence == rate == assurance == 1 // 2
            @test n == 2m + 1 && total == 2n - 1
        end
        @test plan(total).status === :ready
        if n > 1
            short = plan(n - 1)
            @test short.status === :limit
            @test isnothing(short.required_shortlists) && isnothing(short.upper_miss)
            @test isnothing(short.questions) && isnothing(short.probability)
        end
        if total > n
            short = plan(total - 1)
            @test short.status === :limit
            @test short.required_shortlists == n && short.upper_miss == result.upper_miss
            @test isnothing(short.questions) && isnothing(short.probability)
        end
    end
end
end
