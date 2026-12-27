using Test
import LifeAI
using LifeAI: ContinuationSetCalibration, fit_continuation_set, continuation_prediction_set,
    evaluate_continuation_sets, continuation_distribution, score_hf_continuations, top_hf_continuations

@testset "Finite-sample ranks, inclusive thresholds and unscaled prediction weights" begin
    row(id, p) = (; token_ids=[id], logprob=log(p))
    report = (; ranking=:sum, results=[row(1, 1/8), row(1, 1/8), row(2, 1/4),
                                     row(3, 1/2), row(4, 1/8)])
    # The three target losses in input order are log(8), log(2), log(4).
    reports = fill(report, 3)
    targets = (UInt8(2), Int128(4), 3)
    fit = fit_continuation_set(reports, targets; coverage=1//2)
    @test fit isa ContinuationSetCalibration && !ismutable(fit)
    @test fit.count === 3 && fit.rank === 2
    @test fit.coverage === 0.5 && fit.temperature === 1.0 && fit.ranking === :sum
    @test fit.threshold isa Float64 && fit.threshold ≈ log(4)
    selected = continuation_prediction_set(fit, report)
    @test selected.indices isa Vector{Int} && selected.indices == [3, 4]
    @test selected.probabilities isa Vector{Float64} && selected.probabilities ≈ [1/4, 1/2]
    @test selected.singleton_index === nothing

    strict = fit_continuation_set(reports, targets; coverage=0.25)
    @test strict.rank == 1 && strict.threshold ≈ log(2)
    winner = continuation_prediction_set(strict, report)
    @test winner.indices == [4] && winner.singleton_index === 4
    @test winner.probabilities ≈ [0.5]
    uniform = (; ranking=:sum, results=[row(i, 1/3) for i in 1:3])
    none = continuation_prediction_set(strict, uniform)
    @test isempty(none.indices) && isempty(none.probabilities) && isnothing(none.singleton_index)

    wider = fit_continuation_set(reports, targets; coverage=nextfloat(0.5))
    @test wider.rank == 3 && wider.threshold ≈ log(8)
    @test continuation_prediction_set(wider, report).indices == [1, 3, 4, 5]
    for coverage in (nextfloat(0.75), 1)
        all_answers = fit_continuation_set(reports, targets; coverage)
        @test all_answers.rank == 4 && all_answers.threshold == Inf
        @test continuation_prediction_set(all_answers, uniform).indices == [1, 2, 3]
    end
    # A product rounded to the nearest integer must not mask a rank change.
    for (coverage, rank) in ((2/3, 2), (nextfloat(2/3), 3))
        boundary = fit_continuation_set([report, report], (3, 4); coverage)
        @test boundary.rank == rank
    end
    for huge in (typemin(Int):typemax(Int), 0:typemax(Int))
        @test_throws ArgumentError continuation_prediction_set(fit, huge)
    end
    default = fit_continuation_set(fill(report, 9), fill(1, 9))
    @test default.coverage === 0.9 && default.rank == 9 && isfinite(default.threshold)
end

@testset "Per-token ranking, duplicate targets and ties at a nondefault temperature" begin
    row(ids, p) = (; token_ids=ids, logprob=log(p), mean_logprob=log(p) / length(ids))
    report = (; ranking=:mean, results=[row([1, 2], 1/16), row([1, 2], 1/16),
                                       row([1], 1/4), row([3], 1/16)])
    fit = fit_continuation_set(report, big(2); coverage=0.5, temperature=2f0)
    @test fit.count === 1 && fit.rank === 1 && fit.ranking === :mean
    @test fit.temperature === 2.0 && fit.threshold ≈ -log(2/5)
    @test fit == fit_continuation_set((report,), [1]; coverage=0.5, temperature=2)
    tied = continuation_prediction_set(fit, report)
    @test tied.indices == [1, 3] && isnothing(tied.singleton_index)
    @test tied.probabilities ≈ [2/5, 2/5]
    @test continuation_prediction_set(fit, (report,)) == [tied]
end

@testset "Offset axes and independent prediction sets for repeated reports" begin
    rows = [(; token_ids=[i], logprob=log(p)) for (i, p) in ((9, 1.0), (1, 0.25), (1, 0.25), (2, 0.75))]
    report = (; ranking=:sum, results=view(rows, Base.IdentityUnitRange(2:4)))
    reports = view(fill(report, 4), Base.IdentityUnitRange(2:4))
    targets = view([9, 9, 3, 2, 3], Base.IdentityUnitRange(3:5))
    snapshot = deepcopy(rows)
    fit = fit_continuation_set(reports, targets; coverage=0.5)
    @test fit.threshold ≈ -log(0.75)
    batch = continuation_prediction_set(fit, reports)
    @test batch isa Vector && length(batch) == 3
    @test all(r -> r.indices == [3] && r.singleton_index === 3 && r.probabilities ≈ [0.75], batch)
    empty!(batch[1].indices)
    empty!(batch[1].probabilities)
    @test batch[2] == batch[3] == continuation_prediction_set(fit, report)
    quality = evaluate_continuation_sets(fit, reports, targets)
    @test [r.target_index for r in quality.results] == [3, 1, 3]
    @test quality.hits == 2 && quality.singleton_accuracy ≈ 2/3
    @test rows == snapshot
end

@testset "Set coverage counts hits in larger sets and misses for absent answers" begin
    row(id, p) = (; token_ids=[id], logprob=log(p))
    pair = (; ranking=:sum, results=[row(1, 0.5), row(2, 0.5)])
    triple = (; ranking=:sum, results=[row(i, 1/3) for i in 1:3])
    skew = (; ranking=:sum, results=[row(7, 0.25), row(7, 0.25), row(8, 0.75), row(8, 0.75)])
    fit = fit_continuation_set(pair, 1; coverage=0.5)
    reports = [skew, skew, skew, pair, triple]
    quality = evaluate_continuation_sets(fit, reports, (4, 2, nothing, 2, 1))
    @test quality.count === 5 && quality.hits === 2 && quality.coverage ≈ 2/5
    @test quality.mean_size == 1.0 && quality.empty_count === 1
    @test quality.singleton_count === 3 && quality.singleton_accuracy ≈ 1/3
    @test quality.results isa Vector && length(quality.results) == 5
    @test [r.target_index for r in quality.results] == [3, 1, nothing, 2, 1]
    @test [r.hit for r in quality.results] == [true, false, false, true, false]
    for (row, prediction) in zip(quality.results, continuation_prediction_set(fit, reports))
        @test row.hit isa Bool && row.singleton_index === prediction.singleton_index
        @test row.indices == prediction.indices && row.probabilities == prediction.probabilities
    end
    empty!(quality.results[1].indices)
    empty!(quality.results[1].probabilities)
    @test quality.results[3] == only(evaluate_continuation_sets(fit, skew, nothing).results)
    @test evaluate_continuation_sets(fit, skew, 4) == evaluate_continuation_sets(fit, [skew], (3,))
    no_single = evaluate_continuation_sets(fit, (pair, triple), [2, 1])
    @test no_single.coverage == 0.5 && no_single.singleton_count == 0
    @test isnothing(no_single.singleton_accuracy)
end

@testset "Validate all inputs even when the finite-sample threshold is infinite" begin
    row = (; token_ids=[1], logprob=-1.0, mean_logprob=-1.0)
    report = (; ranking=:sum, results=[row])
    fit = fit_continuation_set(report, 1)
    @test fit.rank == 2 && fit.threshold == Inf
    @test continuation_prediction_set(fit, report).singleton_index === 1
    for bad in (true, false, 0, -1, Inf, -Inf, NaN, "1", nothing, big(2)^2048, BigFloat(2)^(-2048))
        @test_throws ArgumentError fit_continuation_set(report, 1; coverage=bad)
        @test_throws ArgumentError fit_continuation_set(report, 1; temperature=bad)
    end
    @test_throws ArgumentError fit_continuation_set(report, 1; coverage=nextfloat(1.0))
    for target in (nothing, missing, true, false, 0, 2, big(typemax(Int)) + 1, 1.0, "1")
        @test_throws ArgumentError fit_continuation_set(report, target)
        @test_throws ArgumentError fit_continuation_set([report, report], (1, target))
        if !isnothing(target)
            @test_throws ArgumentError evaluate_continuation_sets(fit, report, target)
        end
    end
    for (rs, ys) in (([], []), (report, [1]), ((report,), 1), ([report], [1, 1]), ((report, report), [1]))
        @test_throws ArgumentError fit_continuation_set(rs, ys)
        @test_throws ArgumentError evaluate_continuation_sets(fit, rs, ys)
    end
    @test_throws ArgumentError continuation_prediction_set(nothing, report)
    @test_throws ArgumentError continuation_prediction_set(fit, ())
    for bad in (nothing, [report], merge(report, (; ranking=:mean)), merge(report, (; indices=[1])),
                (; ranking=:sum, results=[]), (; ranking=:sum, results=[row, merge(row, (; logprob=-2.0))]))
        @test_throws ArgumentError fit_continuation_set((report, bad), [1, 1])
        @test_throws ArgumentError continuation_prediction_set(fit, (report, bad))
        @test_throws ArgumentError evaluate_continuation_sets(fit, (report, bad), (1, nothing))
    end
end

@testset "Fit and apply prediction sets without repeating decoder calls" begin
    calls = Ref(0)
    logits = reshape(log.([0.75, 0.25]), :, 1, 1)
    function advance(id, parent)
        calls[] += 1
        return logits, parent + 1
    end
    prompt = LifeAI._hf_scoring_prompt(advance, [1], nothing, 2, 2, logits, 0)
    labels = [[1, 1], [2, 1], [1, 1]]
    for ranking in (:sum, :mean)
        full = score_hf_continuations(prompt, labels; ranking)
        before = calls[]
        fit = fit_continuation_set(full, 3; coverage=0.5)
        chosen = continuation_prediction_set(fit, full)
        @test chosen.indices == [1] && chosen.singleton_index === 1
        @test chosen.probabilities == continuation_distribution(full).probabilities[1:1]
        @test evaluate_continuation_sets(fit, full, 3).coverage == 1.0
        @test calls[] == before
        top = top_hf_continuations(prompt, labels; ranking, k=length(labels))
        @test_throws ArgumentError fit_continuation_set(top, 1)
        @test_throws ArgumentError continuation_prediction_set(fit, top)
        @test_throws ArgumentError evaluate_continuation_sets(fit, top, 1)
    end
end

@testset "Summary-only sets retain exact metrics, inclusive NLL boundaries and validation" begin
    report(scores) = (; ranking=:sum, results=[(; token_ids=[i], logprob=scores[i]) for i in (1, 2, 2, 3)])
    rare = report((0.0, -1000.0, -1001.0))
    sparse = report((0.0, -2000.0, -3000.0))
    flat = report((0.0, 0.0, 0.0))
    mixed = [flat, sparse, rare, rare, sparse, flat]
    reports = view(mixed, Base.IdentityUnitRange(2:6))
    targets = view([9, 9, 9, 1, 3, 4, nothing, 2], Base.IdentityUnitRange(4:8))
    for (target, coverage) in ((1, 0.5), (3, 0.5), (1, 1.0))
        fit = fit_continuation_set(rare, target; coverage)
        for (rs, ys) in ((reports, targets), (rare, 3), (sparse, nothing), ((rare, flat), (4, 1)))
            expected = evaluate_continuation_sets(fit, rs, ys)
            @test evaluate_continuation_sets(fit, rs, ys; summary_only=false) == expected
            @test evaluate_continuation_sets(fit, rs, ys; summary_only=true) ==
                  merge(expected, (; results=nothing))
        end
        for bad in (0, 5, false, missing)
            @test_throws ArgumentError evaluate_continuation_sets(fit, [rare, flat], (1, bad);
                                                                  summary_only=true)
        end
        @test_throws ArgumentError evaluate_continuation_sets(fit, merge(rare, (; ranking=:mean)),
                                                              nothing; summary_only=true)
    end
    boundary = fit_continuation_set(rare, 3; coverage=0.5)
    # Both nonwinning probabilities underflow to zero. Only the first lies
    # on the inclusive threshold, even when referenced via its duplicate.
    quality = evaluate_continuation_sets(boundary, reports, targets; summary_only=true)
    @test quality.hits == 3 && quality.singleton_count == 2
    @test quality.singleton_accuracy == 0.5 && quality.mean_size == 9/5
end
