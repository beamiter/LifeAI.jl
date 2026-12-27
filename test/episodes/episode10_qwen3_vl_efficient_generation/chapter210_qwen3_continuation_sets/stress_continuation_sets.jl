# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter210ContinuationSets
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

function binary_report(gap)
    # The correct answer is repeated. Both occurrences have the same
    # logit advantage over the only other class.
    rows = [(; token_ids=[i], logprob=i == 1 ? gap : 0.0) for i in (1, 2, 1)]
    return (; ranking=:sum, results=rows)
end

function leave_one_out(reports, coverage)
    hits = 0
    for held in eachindex(reports)
        calibration = [reports[i] for i in eachindex(reports) if i != held]
        fit = LifeAI.fit_continuation_set(calibration, fill(3, length(calibration)); coverage)
        prediction = LifeAI.continuation_prediction_set(fit, reports[held])
        hits += 1 in prediction.indices
    end
    return hits
end

@testset "Exact leave-one-out coverage over exchangeable positions" begin
    # Holding each position out once enumerates the test position of a
    # uniformly permuted population. NLL is strictly decreasing in the gap.
    for gaps in ([3, -2, 1, 4, -1, 0, -3, 2], [3, -2, 1, 3, -2, 0, -2, 1])
        reports = binary_report.(gaps)
        n = length(reports)
        ordered = sort(gaps; rev=true)
        for k in 1:n
            # All points tied at the boundary are included.
            expected = count(>=(ordered[k]), gaps)
            hits = leave_one_out(reports, k / n)
            @test hits == expected && hits >= k
        end
    end
end

function sample_question(rng, ranking, scale, temperature)
    n = rand(rng, 2:12)
    classes = map(1:n) do i
        token_ids = fill(i, mod1(i, 5))
        logprob = scale * randn(rng)
        (; token_ids, logprob, mean_logprob=logprob / length(token_ids))
    end
    # Normalize one copy of each class before introducing any duplicates.
    field = ranking === :sum ? :logprob : :mean_logprob
    losses, probabilities = setprecision(BigFloat, 256) do
        logits = BigFloat[getproperty(row, field) for row in classes] ./ temperature
        weights = exp.(logits)
        p = weights ./ sum(weights)
        Float64.(-log.(p)), Float64.(p)
    end
    order = shuffle!(rng, [1:n; rand(rng, 1:n, n)])
    answer = rand(rng, 1:n)
    push!(order, answer)
    report = (; ranking, results=deepcopy(classes[order]))
    first_indices = [findfirst(==(i), order) for i in 1:n]
    return (; report, target=length(order), loss=losses[answer],
            losses, probabilities, first_indices)
end

function matches(prediction, q, threshold)
    classes = findall(<=(threshold), q.losses)
    sort!(classes; by=i -> q.first_indices[i])
    indices = q.first_indices[classes]
    singleton = length(indices) == 1 ? only(indices) : nothing
    return prediction.indices == indices && prediction.singleton_index === singleton &&
        length(prediction.probabilities) == length(indices) &&
        all(isapprox.(prediction.probabilities, q.probabilities[classes]; rtol=4e-13))
end

@testset "Thresholds and unnormalized subset mass against a BigFloat oracle" begin
    rng = Xoshiro(210)
    for ranking in (:sum, :mean), k in (1, 4, 9, 15, 16)
        scale = ldexp(1.0, rand(rng, -960:960))
        temperature = scale * exp2(4rand(rng) - 2)
        questions = [sample_question(rng, ranking, scale, temperature) for _ in 1:23]
        calibration = questions[1:15]
        reports = [q.report for q in calibration]
        targets = [q.target for q in calibration]
        coverage = (k - 0.25) / 16
        threshold = k > length(calibration) ? Inf : sort([q.loss for q in calibration])[k]
        fit = LifeAI.fit_continuation_set(reports, targets; coverage, temperature)
        @test fit.rank == k && fit.ranking === ranking
        @test isapprox(fit.threshold, threshold; rtol=4e-13)
        # Include calibration rows as well, so the exact boundary is exercised.
        batch = LifeAI.continuation_prediction_set(fit, [q.report for q in questions])
        @test length(batch) == length(questions) &&
            all(matches(p, q, threshold) for (p, q) in zip(batch, questions))
    end
end

function report_for(scores)
    return (; ranking=:sum, results=[(; token_ids=[i], logprob=x)
                                    for (i, x) in enumerate(scores)])
end

@testset "Compare NLL even when different probabilities round to zero or one" begin
    rare = report_for([0.0, -1000.0, -999.0, -1001.0])
    fit = LifeAI.fit_continuation_set(rare, 2; coverage=0.5)
    prediction = LifeAI.continuation_prediction_set(fit, rare)
    @test fit.threshold == 1000.0 && prediction.indices == [1, 2, 3]
    @test prediction.probabilities == [1.0, 0.0, 0.0] && isnothing(prediction.singleton_index)

    confident = report_for([0.0; fill(-746.0, 100)])
    fit = LifeAI.fit_continuation_set(confident, 1; coverage=0.5)
    @test fit.threshold == Float64(log1p(100 * exp(BigFloat(-746)))) > 0
    other = report_for([0.0; fill(-746.0, 200)])
    @test isempty(LifeAI.continuation_prediction_set(fit, other).indices)

    huge = floatmax(Float64)
    finite = report_for([-huge / 2, huge])
    infinite = report_for([-huge, huge])
    fit = LifeAI.fit_continuation_set(finite, 1; coverage=0.5, temperature=1.5)
    @test fit.threshold == huge
    @test LifeAI.continuation_prediction_set(fit, infinite).singleton_index === 2
    fit = LifeAI.fit_continuation_set(infinite, 1; coverage=0.5, temperature=1.5)
    @test fit.rank == 1 && fit.threshold == Inf
    @test LifeAI.continuation_prediction_set(fit, infinite).indices == [1, 2]
end
end
