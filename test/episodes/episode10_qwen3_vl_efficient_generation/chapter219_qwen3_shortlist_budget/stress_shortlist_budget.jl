# Verify both integer maxima independently of the package's beta functions.
module Chapter219ShortlistBudget
using Test
using LifeAI: continuation_shortlist_budget as budget

function tails(n, p)
    a, b = big(numerator(p)), big(denominator(p))
    masses = [binomial(big(n), i) * a^i * (b - a)^(n-i) for i in 0:n]
    return reverse(cumsum(reverse(masses))) .// (b^n)
end

@testset "Exact collection and miss budgets by enumerating all outcomes" begin
    for n in (1, 2, 5, 13, 40, 64), q in (1//8, 1//2, 3//4, 1//1)
        collection = tails(n, q)
        for a in (1//16, 1//2, 7//8, 1//1)
            k = findlast(>=(a), collection) - 1
            for (limit, c) in ((1//8, 15//16), (1//2, 13//16), (1//2, 1//2), (1//1, 1//2))
                b = budget(n; shortlist_rate=q, assurance=a, max_miss=limit, confidence=c)
                @test b.shortlists == k
                if k == 0
                    @test b.status === :no_shortlists && isnothing(b.probability)
                    continue
                end
                @test b.probability ≈ Float64(collection[k + 1]) rtol=1e-12
                # P(X > m) corresponds to element m+2. A unit limit also
                # accepts m == k because the upper endpoint is then exactly 1.
                m = limit == 1 ? k : findlast(>=(c), tails(k, limit)) - 2
                if m < 0
                    @test b.status === :insufficient && isnothing(b.miss_budget)
                else
                    @test b.status === :ready && b.miss_budget == m && b.upper_miss <= limit
                end
            end
        end
    end
end
end
