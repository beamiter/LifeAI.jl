using Test
import LifeAI
using LifeAI: fit_continuation_temperature, evaluate_continuations,
    score_hf_continuations, top_hf_continuations

@testset "Temperature selection depends on the loss and ignores uncovered labels" begin
    # The two covered labels lead by 1 nat and trail by 12 nats respectively.
    # The large error dominates NLL, while its Brier loss is already near 2.
    hit = (; ranking=:sum, results=[(; token_ids=[i], logprob=-score)
                                   for (i, score) in ((1, 2), (2, 1), (2, 1))])
    miss = (; ranking=:mean, results=[(; token_ids=[3, 4], mean_logprob=-13.0),
                                       (; token_ids=[5], mean_logprob=-1.0)])
    reports = Any[hit, miss, miss]
    targets = (UInt8(3), Int128(1), nothing)
    snapshot = deepcopy(reports)
    nll = fit_continuation_temperature(reports, targets)
    brier = fit_continuation_temperature(reports, targets; metric=:brier)
    @test nll.metric === :nll && nll.temperature === 4.0
    @test brier.metric === :brier && brier.temperature === 0.5
    @test nll.count === 3 && nll.covered === 2
    @test nll.trials isa Vector && nll.trials == brier.trials
    @test [r.temperature for r in nll.trials] == [0.5, 1.0, 2.0, 4.0]
    for trial in nll.trials
        t = trial.temperature
        @test trial.mean_nll ≈ (log1p(exp(-1/t)) + log1p(exp(12/t))) / 2
        @test trial.mean_brier ≈ inv(1 + exp(1/t))^2 + inv(1 + exp(-12/t))^2
        direct = evaluate_continuations((hit, miss), [2, 1]; temperature=t)
        @test trial.mean_nll ≈ direct.mean_nll
        @test trial.mean_brier ≈ direct.mean_brier
    end
    empty!(nll.trials)
    @test fit_continuation_temperature(reports, targets).trials == brier.trials
    @test reports == snapshot
end

@testset "Stable ties, single reports and positional pairing on offset views" begin
    rows = [(; token_ids=[id], logprob=-2.0) for id in (9, 1, 2, 2)]
    report = (; ranking=:sum, results=view(rows, Base.IdentityUnitRange(2:4)))
    reports = view(fill(report, 3), Base.IdentityUnitRange(2:3))
    targets = view([9, 9, 3, 1], Base.IdentityUnitRange(3:4))
    grid = view([0.0, 3.0, 0.5, 1.0], Base.IdentityUnitRange(2:4))
    for metric in (:nll, :brier)
        fit = fit_continuation_temperature(reports, targets; temperatures=grid, metric)
        @test fit.temperature === 3.0 && fit.metric === metric
        @test fit.count == fit.covered == 2
        @test fit.trials isa Vector && [r.temperature for r in fit.trials] == collect(grid)
        @test all(r -> r.mean_nll ≈ log(2) && r.mean_brier ≈ 0.5, fit.trials)
        single = fit_continuation_temperature(report, big(3); temperatures=(1//2, 3f0), metric)
        @test single == fit_continuation_temperature((report,), [2]; temperatures=[0.5, 3], metric)
        @test single.count == single.covered == 1 && single.temperature === 0.5
    end
    one = (; ranking=:sum, results=[first(rows)])
    trial = only(fit_continuation_temperature(one, 1; temperatures=(2,)).trials)
    @test trial.temperature === 2.0 && iszero(trial.mean_nll) && iszero(trial.mean_brier)
end

@testset "Round a tiny Brier score after summing all squared errors" begin
    # At T=1 each squared error rounds to zero in the binary case, but
    # their sum is the least positive Float64. Rounding early ties the grid.
    gap = 372.7
    for n in (1, 64)
        rows = [(; token_ids=[i], logprob=i == 1 ? 0.0 : -gap) for i in 1:n+1]
        report = (; ranking=:sum, results=rows)
        expected = setprecision(BigFloat, 128) do
            w = exp(-BigFloat(gap))
            Float64(n * (n + 1) * (w / (1 + n * w))^2)
        end
        @test expected > 0
        q = evaluate_continuations(report, 1)
        @test only(q.results).brier == q.mean_brier == expected
        fit = fit_continuation_temperature(report, 1; temperatures=(1.0, 0.9), metric=:brier)
        @test [t.mean_brier for t in fit.trials] == [expected, 0.0]
        @test fit.temperature == 0.9
    end
end

@testset "Alternate small, large and uncovered reports in the same batch" begin
    row(i) = (; token_ids=[i, 1], logprob=-Float64(i))
    rows = row.([9, 7, 6, 5, 4, 3, 2, 7, 2, 1, 1])
    small = (; ranking=:sum, results=view(rows, Base.IdentityUnitRange(2:9)))
    large = (; ranking=:sum, results=view(rows, Base.IdentityUnitRange(2:11)))
    one = (; ranking=:sum, results=[row(2)])
    reports = [small, large, one, small, large, small]
    targets = [8, 10, 1, nothing, 7, 1]
    snapshot = deepcopy(reports)
    fit = fit_continuation_temperature(reports, targets)
    @test fit.covered == 5
    for (; temperature, mean_nll, mean_brier) in fit.trials
        batch = evaluate_continuations(reports, targets; temperature)
        @test batch.results == [only(evaluate_continuations(r, t; temperature).results)
                                for (r, t) in zip(reports, targets)]
        @test [r.target_index for r in batch.results] == [6, 9, 1, nothing, 1, 1]
        @test batch.mean_nll ≈ mean_nll && batch.mean_brier ≈ mean_brier
    end
    @test reports == snapshot
    for report in (small, large)
        bad = deepcopy(report)
        bad.results[end] = merge(bad.results[end], (; logprob=-100.0))
        @test_throws ArgumentError evaluate_continuations([one, bad], (1, nothing))
        @test_throws ArgumentError fit_continuation_temperature([one, bad], (1, nothing))
    end
end

@testset "A nonfinite loss disqualifies only the affected metric" begin
    report = (; ranking=:sum, results=[(; token_ids=[1], logprob=0.0),
                                       (; token_ids=[2], logprob=-floatmax(Float64))])
    temperatures = (0.25, 0.5)
    @test_throws ArgumentError fit_continuation_temperature(report, 2; temperatures)
    fit = fit_continuation_temperature(report, 2; temperatures, metric=:brier)
    @test fit.temperature === 0.25
    @test all(r -> r.mean_nll == Inf && r.mean_brier == 2.0, fit.trials)
    mixed = fit_continuation_temperature(report, 2; temperatures=(0.5, 2.0))
    @test mixed.temperature === 2.0 && isfinite(last(mixed.trials).mean_nll)
end

@testset "Reject invalid grids, targets and incomplete reports before selection" begin
    row = (; token_ids=[1], logprob=-1.0)
    report = (; ranking=:sum, results=[row])
    large = big(2)^53
    for temperatures in ((), [], 1, nothing, (true, 2), (1, 0), [-1], [Inf], [NaN], ["1"],
                         (big(2)^2048,), (BigFloat(2)^(-2048),), (1, 1.0), (large, large + 1))
        @test_throws ArgumentError fit_continuation_temperature(report, 1; temperatures)
    end
    for metric in (:accuracy, :mean_nll, "brier", nothing, true)
        @test_throws ArgumentError fit_continuation_temperature(report, 1; metric)
    end
    for target in (nothing, missing, false, true, 0, 2, 1.0, big(typemax(Int)) + 1)
        @test_throws ArgumentError fit_continuation_temperature(report, target)
    end
    for (rs, ys) in (([], []), (report, [1]), ([report], 1), ([report], [1, 1]),
                     ((report, report), [1]), ([report, report], (nothing, nothing)))
        @test_throws ArgumentError fit_continuation_temperature(rs, ys)
    end
    for invalid in (nothing, [report], merge(report, (; indices=[1])),
                    (; ranking=:sum, results=[row, merge(row, (; logprob=-2.0))]))
        @test_throws ArgumentError fit_continuation_temperature((report, invalid), (1, nothing))
    end
end

@testset "Fit an interior temperature without repeating continuation decoding" begin
    calls = Ref(0)
    logits = reshape(log.([0.75, 0.25]), :, 1, 1)
    function advance(id, parent)
        calls[] += 1
        return logits, parent + 1
    end
    prompt = LifeAI._hf_scoring_prompt(advance, [1], nothing, 2, 2, logits, 0)
    labels = [[1, 1], [2, 1], [1, 1]]
    report = score_hf_continuations(prompt, labels)
    @test calls[] == report.decode_steps == 2
    # Each label has the same suffix probability. A 3:1 empirical frequency
    # therefore matches the two distinct candidates at temperature 1.
    for metric in (:nll, :brier)
        fit = fit_continuation_temperature(fill(report, 4), (3, 1, 2, 3);
                                           temperatures=(2, 1//2, 1, 4), metric)
        @test fit.temperature === 1.0
        @test fit.trials[3].mean_nll ≈ -0.75log(0.75) - 0.25log(0.25)
        @test fit.trials[3].mean_brier ≈ 3/8
    end
    @test calls[] == 2
    top = top_hf_continuations(prompt, labels; k=length(labels))
    @test_throws ArgumentError fit_continuation_temperature(top, 1)
end

@testset "Packed calibration keeps row boundaries and missing-label positions" begin
    function question(n)
        ids = [collect(1:n); 1; n]
        return (; ranking=:sum, results=[(; token_ids=[i], logprob=-Float64(i)) for i in ids])
    end
    # Start with a single class so later rows exceed the initial capacity.
    # Alternating short and long reports also forces both slot lookup paths.
    reports = [question(n) for n in (1, 3, 17, 4, 69, 2, 1, 9)]
    targets = Union{Int,Nothing}[3, nothing, 18, 6, 71, 1, 2, 10]
    grid = (2.0, 0.5, 1.0, 0.01)
    for metric in (:nll, :brier)
        fit = fit_continuation_temperature(reports, targets; temperatures=grid, metric)
        @test fit.covered == length(targets) - 1
        @test Tuple(row.temperature for row in fit.trials) == grid
        for row in fit.trials
            result = evaluate_continuations(reports, targets; temperature=row.temperature)
            @test row.mean_nll === result.mean_nll
            @test row.mean_brier === result.mean_brier
        end
    end
end
