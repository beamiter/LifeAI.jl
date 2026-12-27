# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter209ContinuationCalibration
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

# Keep an independent list of classes for the oracle. Only the public
# report gets shuffled and expanded with repeated token sequences.
function question(totals, answer; ranking=:sum, order=eachindex(totals))
    classes = map(eachindex(totals)) do i
        token_ids = fill(i, mod1(i, 4))
        logprob = totals[i]
        (; token_ids, logprob, mean_logprob=logprob / length(token_ids))
    end
    scores = ranking === :sum ? totals : [row.mean_logprob for row in classes]
    report = (; ranking, results=deepcopy(classes[order]))
    target = isnothing(answer) ? nothing : findlast(==(answer), order)
    return (; report, target, scores, answer)
end

function oracle(covered, temperature)
    # Resolve tiny tails before subtracting one from the winning weight.
    # Accumulate in high precision after rounding each NLL to Float64, so
    # only a genuine infinite per-item loss makes the average infinite.
    return setprecision(BigFloat, 1152) do
        nll = brier = BigFloat(0)
        for q in covered
            scores = BigFloat.(q.scores)
            logits = (scores .- maximum(scores)) ./ temperature
            weights = exp.(logits)
            total = sum(weights)
            nll += Float64(log(total) - logits[q.answer])
            errors = weights ./ total
            errors[q.answer] -= 1
            brier += sum(abs2, errors)
        end
        (; temperature, mean_nll=Float64(nll / length(covered)),
           mean_brier=Float64(brier / length(covered)))
    end
end

function check_grid(questions, temperatures)
    covered = filter(q -> !isnothing(q.answer), questions)
    expected = [oracle(covered, t) for t in temperatures]
    reports = [q.report for q in questions]
    targets = [q.target for q in questions]
    near(x, y) = isapprox(x, y; rtol=4e-13, atol=3nextfloat(0.0))
    for (metric, field) in ((:nll, :mean_nll), (:brier, :mean_brier))
        losses = getproperty.(expected, field)
        if !any(isfinite, losses)
            @test_throws ArgumentError LifeAI.fit_continuation_temperature(
                reports, targets; temperatures, metric)
            continue
        end
        fit = LifeAI.fit_continuation_temperature(reports, targets; temperatures, metric)
        @test (fit.metric, fit.count, fit.covered) == (metric, length(questions), length(covered))
        @test fit.temperature === expected[argmin(losses)].temperature
        @test fit.trials isa Vector && length(fit.trials) == length(expected)
        @test all(zip(fit.trials, expected)) do (trial, ref)
            trial.temperature === ref.temperature && near(trial.mean_nll, ref.mean_nll) &&
                near(trial.mean_brier, ref.mean_brier)
        end
    end
end

@testset "Tiny residuals, underflowed target weights and extreme losses" begin
    # A probability rounded to one still has a nonzero squared error.
    for gap in (18.0, 42.0, 315.0)
        check_grid([question([-gap, 0.0, -gap - 1], 2)], (1.0, 0.9, 1.5))
    end
    # All Brier scores tie at two. NLL still distinguishes these temperatures.
    check_grid([question([0.0, -1000.0], 2)], (0.5, 1.0, 0.25))
    huge, tiny = floatmax(Float64), nextfloat(0.0)
    finite = question([-huge, 0.0], 1)
    check_grid(fill(finite, 3), (0.5, 2.0, 1.0))
    check_grid([finite], (0.5, tiny))
    check_grid([question([-huge / 2, huge], 1)], (1.5, huge, 1.0))
    check_grid([question([-tiny, 0.0, tiny], 3)], (huge, 2tiny, tiny))
end

@testset "Representable losses and entropy from individually underflowed weights" begin
    temperatures = (1.0, 0.9)
    for n in (1, 100)
        report = question([0.0; fill(-746.0, n)], 1).report
        # For n identical tails with gap g, entropy is log(Z) + g*(Z-1)/Z.
        # Even one such tail contributes entropy when its mass rounds to zero.
        expected = setprecision(BigFloat, 1152) do
            map(temperatures) do t
                gap = BigFloat(746) / t
                tail = n * exp(-gap)
                nll = log1p(tail)
                (; nll=Float64(nll), entropy=Float64(nll + gap * tail / (1 + tail)))
            end
        end
        d = LifeAI.continuation_distribution(report)
        @test all(iszero, d.probabilities[2:end])
        @test isapprox(d.entropy, expected[1].entropy; rtol=0.01, atol=2nextfloat(0.0))
        # With 100 tails the loss at T=1 is positive, breaking the apparent tie.
        fit = LifeAI.fit_continuation_temperature(report, 1; temperatures)
        @test [trial.mean_nll for trial in fit.trials] == [ref.nll for ref in expected]
        @test fit.temperature === (n == 100 ? 0.9 : 1.0)
    end

    # All nonwinning gaps overflow. No finite tail is available to rescale.
    huge = floatmax(Float64)
    report = question([-huge, huge, -huge], 2).report
    d = LifeAI.continuation_distribution(report)
    @test d.logprobs == [-Inf, 0.0, -Inf] && iszero(d.entropy)
    fit = LifeAI.fit_continuation_temperature(report, 2; temperatures)
    @test all(t -> iszero(t.mean_nll) && iszero(t.mean_brier), fit.trials)
    @test fit.temperature === first(temperatures)
end

@testset "Temperature search against canonical class scores" begin
    rng = Xoshiro(209)
    for trial in 1:16
        scale = ldexp(1.0, rand(rng, -960:960))
        temperatures = shuffle!(rng, scale .* [0.125, 0.5, 1.0, 1.75, 4.0])
        questions = map(1:8) do i
            n = rand(rng, 3:12)
            totals = scale .* randn(rng, n)
            answer = i == 1 ? nothing : (i % 3 == 0 ? rand(rng, 1:n) : argmax(totals))
            order = shuffle!(rng, [1:n; rand(rng, 1:n, n)])
            isnothing(answer) || push!(order, answer)
            question(totals, answer; ranking=iseven(i) ? :mean : :sum, order)
        end
        @testset "trial $trial" begin
            check_grid(questions, temperatures)
        end
    end
end

@testset "Sparse coverage with shifted report, row, target and grid axes" begin
    n = 16_384
    rows = [(; token_ids=[i], logprob=-Float64(i)) for i in (9, 2, 1, 1)]
    report = (; ranking=:sum, results=view(rows, Base.IdentityUnitRange(2:4)))
    reports = view(fill(report, n + 1), Base.IdentityUnitRange(2:n+1))
    targets = view(fill!(Vector{Union{Int,Nothing}}(undef, n + 2), nothing),
                   Base.IdentityUnitRange(3:n+2))
    targets[begin], targets[end] = 3, 1
    temperatures = view([NaN, 2.0, 0.25, 1.0], Base.IdentityUnitRange(2:4))
    actual = LifeAI.fit_continuation_temperature(reports, targets; temperatures)
    covered = LifeAI.fit_continuation_temperature(
        fill((; ranking=:sum, results=rows[2:3]), 2), [2, 1]; temperatures=(2.0, 0.25, 1.0))
    @test actual.count == n && actual.covered == 2
    @test actual.temperature == covered.temperature && actual.trials == covered.trials
end
end
