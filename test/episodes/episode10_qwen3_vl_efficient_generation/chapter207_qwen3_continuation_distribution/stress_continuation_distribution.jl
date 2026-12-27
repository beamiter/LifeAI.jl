# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter207ContinuationDistribution
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

function reference(report, temperature)
    rows = report.results
    indices = unique(i -> rows[i].token_ids, eachindex(rows))
    field = report.ranking === :sum ? :logprob : :mean_logprob
    scores = Float64[getproperty(rows[i], field) for i in indices]
    best_index = indices[findfirst(==(maximum(scores)), scores)]
    # Enough precision to resolve a single Float64 subnormal added to one.
    # Keep log weights even when exponentiation underflows in MPFR itself.
    return setprecision(BigFloat, 1152) do
        scaled = BigFloat.(scores) ./ BigFloat(temperature)
        offsets = scaled .- maximum(scaled)
        weights = exp.(offsets)
        total = sum(weights)
        logs = offsets .- log(total)
        entropy = -sum(weights .* logs) / total
        (; indices, best_index, probabilities=Float64.(weights ./ total),
           logprobs=Float64.(logs), entropy=Float64(entropy))
    end
end

function check_distribution(actual, report, temperature)
    expected = reference(report, temperature)
    @test actual.indices == expected.indices && actual.best_index == expected.best_index
    @test actual.ranking === report.ranking && actual.temperature === temperature
    @test all(>=(0), actual.probabilities) && sum(actual.probabilities) ≈ 1.0
    # Compare entries separately so a dominant candidate cannot hide a lost
    # tail. The entropy contribution of a rounded subnormal carries a factor
    # of up to about 745 from the absolute log probability.
    tiny = nextfloat(0.0)
    @test all(isapprox.(actual.probabilities, expected.probabilities; rtol=3e-13, atol=2tiny))
    @test all(isapprox.(actual.logprobs, expected.logprobs; rtol=3e-13, atol=2tiny))
    @test isapprox(actual.entropy, expected.entropy;
                   rtol=3e-13, atol=750tiny * length(expected.indices))
end

@testset "Extreme gaps, offsets and temperatures" begin
    huge, tiny = floatmax(Float64), nextfloat(0.0)
    for (scores, temperature) in (
        ([-huge, huge, 0.0, huge], huge),           # gap overflows before scaling
        ([-huge / 2, huge], 1.5),                  # exact log weight is -floatmax
        ([prevfloat(huge), huge], eps(huge)),       # preserve a one-ulp gap
        ([-huge, -huge, -huge], tiny),             # scaling first would give -Inf
        ([-tiny, 0.0, tiny], tiny),                # reciprocal temperature overflows
        ([-1.0, 0.0, 0.0], tiny),                 # -Inf log probability, zero mass
        ([0.0, tiny, -tiny], huge),                # equal weights, different scores
        ([-0.0, 0.0, -50.0], 1.0),               # exact signed-zero tie
        ([0.0, -700.0, -1000.0], 1.0),           # tiny winner log and lost tail mass
    )
        @testset "scores=$scores, temperature=$temperature" begin
            rows = [(; token_ids=[i], logprob=x) for (i, x) in enumerate(scores)]
            report = (; ranking=:sum, results=rows)
            check_distribution(LifeAI.continuation_distribution(report; temperature),
                               report, temperature)
        end
    end
end

function random_report(rng, ranking, scale)
    n = rand(rng, 1:24)
    scores = rand(rng, Bool) ? randn(rng, n) : rand(rng, -4:4, n)
    order = shuffle!(rng, [1:n; rand(rng, 1:n, rand(rng, 1:2n))])
    rows = map(order) do i
        token_ids = fill(i, mod1(i, 5))
        logprob = scale * scores[i]
        (; token_ids, logprob, mean_logprob=logprob / length(token_ids))
    end
    return (; ranking, results=rows)
end

@testset "Mixed rankings and duplicate answers across binary scales" begin
    rng = Xoshiro(207)
    for trial in 1:32
        scale = ldexp(1.0, rand(rng, -1000:1000))
        temperature = scale * exp2(12rand(rng) - 6)
        a = random_report(rng, :sum, scale)
        b = random_report(rng, :mean, scale)
        reports = iseven(trial) ? (a, b) : [b, a]
        batch = LifeAI.continuation_distribution(reports; temperature)
        @testset "trial $trial, temperature=$temperature" begin
            @test length(batch) == length(reports)
            for (actual, report) in zip(batch, reports)
                check_distribution(actual, report, temperature)
            end
        end
    end
end

@testset "Repeated rows do not require one scratch entry per occurrence" begin
    n = 65_536
    rows = map(1:n) do i
        id = mod1(i, 16)
        (; token_ids=[id], logprob=-Float64(id), mean_logprob=-Float64(id))
    end
    report = (; ranking=:sum, results=rows)
    small = (; ranking=:sum, results=rows[1:16])
    @test LifeAI.continuation_distribution(report) == LifeAI.continuation_distribution(small)
    small_bytes = @allocated LifeAI.continuation_distribution(small)
    bytes = @allocated LifeAI.continuation_distribution(report)
    @info "Allocated bytes for 16 distinct paths" rows_16=small_bytes rows_65536=bytes
    @test bytes < small_bytes + n
end
end
