# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter208ContinuationQuality
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

function reference_row(report, target, temperature)
    rows = report.results
    indices = unique(i -> rows[i].token_ids, eachindex(rows))
    field = report.ranking === :sum ? :logprob : :mean_logprob
    scores = BigFloat[getproperty(rows[i], field) for i in indices]
    best_index = indices[findfirst(==(maximum(scores)), scores)]
    isnothing(target) && return (; best_index, target_index=nothing, correct=false,
                                probability=nothing, nll=nothing, brier=nothing)

    slot = findfirst(i -> rows[i].token_ids == rows[target].token_ids, indices)
    target_index = indices[slot]
    offsets = (scores .- maximum(scores)) ./ temperature
    weights = exp.(offsets)
    total = sum(weights)
    probabilities = weights ./ total
    # Compute the squared distance to the one-hot vector directly, with
    # enough precision for the gap from one to survive the subtraction.
    brier = sum((probabilities[i] - (i == slot))^2 for i in eachindex(indices))
    return (; best_index, target_index, correct=best_index == target_index,
            probability=Float64(probabilities[slot]), nll=Float64(log(total) - offsets[slot]),
            brier=Float64(brier))
end

function matches(value, expected)
    isnothing(expected) && return isnothing(value)
    return value isa Float64 && isapprox(value, expected; rtol=4e-13, atol=3nextfloat(0.0))
end

function check_batch(reports, targets, temperature=1.0)
    actual = LifeAI.evaluate_continuations(reports, targets; temperature)
    # Resolve tiny probability tails even for a target that rounds to one.
    expected = setprecision(BigFloat, 1152) do
        [reference_row(r, t, temperature) for (r, t) in zip(reports, targets)]
    end
    covered = filter(r -> !isnothing(r.target_index), expected)
    n, m = length(expected), length(covered)
    correct = count(r -> r.correct, expected)
    @test (actual.count, actual.covered, actual.correct) === (n, m, correct)
    @test actual.coverage == m / n && actual.accuracy == correct / n
    @test actual.temperature === temperature && length(actual.results) == n
    @test actual.covered_accuracy === (m == 0 ? nothing : correct / m)
    # Average the reported Float64 losses at high precision. A genuine
    # infinite per-answer loss stays infinite, a large finite sum may not.
    average(f) = m == 0 ? nothing : Float64(sum(r -> BigFloat(f(r)), covered) / m)
    @test matches(actual.mean_nll, average(r -> r.nll))
    @test matches(actual.mean_brier, average(r -> r.brier))
    for (row, ref) in zip(actual.results, expected)
        @test (row.best_index, row.target_index, row.correct) ===
              (ref.best_index, ref.target_index, ref.correct)
        @test matches(row.probability, ref.probability) && matches(row.nll, ref.nll)
        @test matches(row.brier, ref.brier)
    end
end

function report_for(scores)
    rows = [(; token_ids=[i], logprob=x) for (i, x) in enumerate(scores)]
    return (; ranking=:sum, results=rows)
end

@testset "Confident predictions and underflowed target probabilities" begin
    for gap in (18.0, 42.0, 315.0)
        # One dominant class and two different tails. Subtracting one from
        # the rounded winning probability loses part of the Brier score.
        report = report_for([-gap, 0.0, -gap - 1])
        check_batch((report,), (2,))
    end
    rare = report_for([0.0, -700.0, -1000.0])
    check_batch((rare, rare, rare), (1, 2, 3))
    check_batch((rare, rare), (nothing, nothing))
end

@testset "Finite and infinite mean loss" begin
    huge = floatmax(Float64)
    finite = report_for([-huge, 0.0])
    infinite = report_for([-huge, huge])
    # Both sum(loss)/3 and sum(loss/3) can overflow here.
    check_batch(fill(finite, 3), [1, 1, 1])
    check_batch(fill(finite, 4), (1, nothing, 2, 1))
    check_batch((infinite, finite, infinite), (1, 2, nothing))
    check_batch((infinite, finite), (1, 2), huge)
end

function random_question(rng, scale, ranking)
    n = rand(rng, 1:16)
    scores = rand(rng, Bool) ? randn(rng, n) : rand(rng, -3:3, n)
    order = shuffle!(rng, [1:n; rand(rng, 1:n, n)])
    push!(order, rand(rng, order))
    rows = map(order) do i
        token_ids = fill(i, mod1(i, 4))
        logprob = scale * scores[i]
        (; token_ids, logprob, mean_logprob=logprob / length(token_ids))
    end
    return (; ranking, results=rows)
end

@testset "Mixed coverage, ranking, and duplicate target positions" begin
    rng = Xoshiro(208)
    for trial in 1:24
        scale = ldexp(1.0, rand(rng, -1000:1000))
        temperature = scale * exp2(12rand(rng) - 6)
        reports = [random_question(rng, scale, iseven(i) ? :mean : :sum) for i in 1:5]
        # The last answer in every report duplicates an earlier row.
        targets = Union{Int,Nothing}[1, nothing, length(reports[3].results),
            rand(rng, eachindex(reports[4].results)), length(reports[5].results)]
        @testset "trial $trial, temperature=$temperature" begin
            check_batch(iseven(trial) ? Tuple(reports) : reports, targets, temperature)
        end
    end
end
end
