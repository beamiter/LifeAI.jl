# An independent small-sample check using exact rational binomial sums.
module Chapter218ShortlistPilot
using Test
using LifeAI: plan_continuation_shortlist_audit as plan

function below(n, k, rate)
    p = Rational{BigInt}(rate)
    return sum(i -> binomial(big(n), i) * p^i * (1 - p)^(n - i), 0:(k - 1))
end

@testset "Largest representable lower endpoint and exact pilot coverage" begin
    for n in (1, 3, 8, 13, 40), confidence in (0.125, 0.5, 0.875, 0.95)
        bounds = [plan(0, k, n; max_miss=1, pilot_confidence=confidence).shortlist_rate
                  for k in 0:n]
        @test first(bounds) == 0
        @test issorted(bounds; lt=<) && allunique(bounds)
        for k in 1:n
            q = bounds[k + 1]
            @test below(n, k, nextfloat(q)) < Rational{BigInt}(confidence) <= below(n, k, q)
        end
        # For every fixed display probability, average over all possible pilots.
        for rate in (1//16, 1//4, 1//2, 3//4, 15//16)
            accepted = searchsortedlast(bounds, rate)
            @test below(n, accepted, rate) >= Rational{BigInt}(confidence)
        end
    end
end

@testset "Fresh questions hit the collection target with no spare question" begin
    for (shown, total) in ((3, 5), (13, 40), (40, 40)), misses in (0, 1, 3)
        p = plan(misses, shown, total)
        @test p.status === :ready
        k, q = p.required_shortlists, p.shortlist_rate
        target = 1 - Rational{BigInt}(p.assurance)
        @test below(p.questions, k, q) <= target < below(p.questions - 1, k, q)
        @test p.probability ≈ Float64(1 - below(p.questions, k, q)) rtol=1e-12
    end
end

end
