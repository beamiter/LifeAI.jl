# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter214MarginAudit
using Test
import LifeAI: _margin_risk_upper

# Finite sums keep this oracle independent of the incomplete beta function.
mass(n, k, p) = binomial(n, k) * p^k * (1 - p)^(n - k)
cdf(n, errors, p) = sum(k -> mass(n, k, p), 0:errors)

function coverage(n, bounds, p)
    return sum(0:n) do k
        bounds[k + 1] >= p ? mass(n, k, p) : zero(p)
    end
end

@testset "One-sided binomial limits and repeated-sample coverage" begin
    @test isnothing(_margin_risk_upper(0, 0, 0.95))
    setprecision(BigFloat, 256) do
        levels = [1e-24, 0.05, 0.5, 0.9, 0.95, prevfloat(1.0)]
        for n in (1, 3, 8, 15, 25)
            limits = [_margin_risk_upper(k, n, c) for k in 0:n, c in levels]
            @test all(issorted, eachrow(limits))  # increasing confidence
            for (j, c) in enumerate(levels)
                bounds = view(limits, :, j)
                @test issorted(bounds)            # increasing error count
                @test last(bounds) == 1.0
                # The true upper bound solves P(X <= k) = 1 - confidence.
                # Bracket it on each side of the computed result.
                tail = 1 - BigFloat(c)
                for k in 0:(n - 1)
                    u = BigFloat(bounds[k + 1])
                    lo, hi = max(0, u - 1e-12), min(1, u + 1e-12)
                    @test 0 <= u <= 1 && cdf(n, k, lo) >= tail >= cdf(n, k, hi)
                end
                # Enumerate every error count at each true risk. The dyadic
                # grid keeps all these small-n probabilities exact in 256 bits.
                @test all(i -> coverage(n, bounds, BigFloat(i) / 64) >= c, 0:64)
            end
        end
    end
end

@testset "Large audits, rare tails and symmetry" begin
    n = 1_000_000
    setprecision(BigFloat, 256) do
        for c in (1e-24, 0.5, 0.95, prevfloat(1.0))
            zero_errors = 1 - (1 - BigFloat(c))^(1 / BigFloat(n))
            one_correct = BigFloat(c)^(1 / BigFloat(n))
            @test _margin_risk_upper(0, n, c) ≈ zero_errors rtol=1e-12
            @test _margin_risk_upper(n - 1, n, c) ≈ one_correct rtol=1e-12
            @test _margin_risk_upper(n, n, c) == 1.0
        end
        u = BigFloat(_margin_risk_upper(1, n, 0.95))
        @test cdf(n, 1, u - 1e-12) >= 1 - BigFloat(0.95) >= cdf(n, 1, u + 1e-12)
        for m in (7, 11, 101, 999, n - 1)
            @test _margin_risk_upper(m ÷ 2, m, 0.5) == 0.5
        end

        # With 98 errors out of 100, the beta CDF is x^99 * (100 - 99x).
        # Direct Float64 comparison loses resolution on subnormal inputs.
        for c in (nextfloat(0.0), floatmin(Float64), 1e-285, 1e-275)
            u = BigFloat(_margin_risk_upper(98, 100, c))
            f(x) = x^99 * (100 - 99x)
            @test f(u - 1e-15) <= c <= f(u + 1e-15)
        end
    end
end
end
