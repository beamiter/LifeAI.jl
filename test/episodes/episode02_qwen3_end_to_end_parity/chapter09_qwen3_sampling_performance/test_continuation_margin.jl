using Test
import LifeAI
using LifeAI: ContinuationMarginCalibration, fit_continuation_margin,
    apply_continuation_margin, evaluate_continuation_margin,
    prepare_hf_candidates, score_hf_continuations, decide_hf_continuation

@testset "Maximum answered subject to calibration error" begin
    row(i, value) = (; token_ids=[i], logprob=value)
    pair(m) = (; ranking=:sum, results=[row(1, -m), row(2, 0), row(2, 0)])
    reports = pair.((0, 1, 2, 4, 3, 2))
    labels = (1, nothing, 2, 3, 1, 3)
    snapshot = deepcopy(reports)
    fit = fit_continuation_margin(reports, labels)
    @test fit isa ContinuationMarginCalibration
    @test fit.ranking === :sum && fit.max_risk === 0.25
    @test reports == snapshot
    @test fit.count == 6 && fit.min_margin === 2.0
    @test [p.answered for p in fit.points] == [1, 2, 4, 5]
    @test [p.risk for p in fit.points] == [0, 1/2, 1/4, 2/5]
    @test fit.points[3] == (; min_margin=2.0, answered=4, correct=3,
                             errors=1, answer_rate=4/6, risk=0.25, accuracy=0.75)
    # The equal-margin block cannot be split, even by reordering the questions.
    other = fit_continuation_margin(reverse(reports), reverse(labels); max_risk=1//4)
    @test other.points == fit.points
    @test fit_continuation_margin(reports, labels; max_risk=prevfloat(0.25)).min_margin == 4

    test = pair.([3.0, 2.0, prevfloat(2.0), 0.0, 5.0])
    decisions = apply_continuation_margin(fit, test)
    @test [d.reason for d in decisions] == [:accepted, :accepted, :low_margin, :tie, :accepted]
    @test [d.best_index for d in decisions] == [2, 2, nothing, nothing, 2]
    empty!(fit.points)
    @test apply_continuation_margin(fit, test) == decisions
    quality = evaluate_continuation_margin(fit, test, [3, nothing, nothing, 2, 1])
    @test quality.count == 5 && quality.answered == 3
    @test quality.correct == 1 && quality.errors == 2
    @test quality.risk == 2/3 && quality.accuracy == 1/3 && quality.answer_rate == 3/5
    @test [r.target_index for r in quality.results] == [2, nothing, nothing, 2, 1]
    @test [r.correct for r in quality.results] == [true, false, false, false, false]
    @test evaluate_continuation_margin(fit, test[1], 3).results == quality.results[1:1]

    for invalid in (fit_continuation_margin(pair(1), nothing),
                    fit_continuation_margin(pair(0), 1; max_risk=1))
        @test isnothing(invalid.min_margin)
        q = evaluate_continuation_margin(invalid, (pair(0), pair(10)), (1, 2))
        @test q.answered == q.correct == q.errors == q.answer_rate == 0
        @test isnothing(q.risk) && isnothing(q.accuracy)
        @test [r.reason for r in q.results] == [:tie, :no_threshold]
    end
end

@testset "Margin inputs and complete reports" begin
    row(i, value) = (; token_ids=[i], logprob=value)
    report = (; ranking=:sum, results=[row(1, -3), row(2, -2)])
    fit = fit_continuation_margin(report, 2)
    for limit in (-eps(), nextfloat(1.0), "0.5", true, NaN, -Inf, Inf, nothing)
        @test_throws ArgumentError fit_continuation_margin(report, 1; max_risk=limit)
    end
    for target in (0, true, -1, 3, 1.0, "A")
        @test_throws ArgumentError fit_continuation_margin(report, target)
        @test_throws ArgumentError evaluate_continuation_margin(fit, report, target)
    end
    peak = floatmax(Float64)
    for bad in (nothing, merge(report, (; indices=[1, 2])),
                (; ranking=:mean, results=[(; token_ids=[i], mean_logprob=-i) for i in 1:2]),
                (; ranking=:sum, results=[row(1, 1), row(1, 1)]),
                (; ranking=:sum, results=[row(1, 1), row(1, 2), row(2, 0)]),
                (; ranking=:sum, results=[row(1, peak), row(2, -peak)]))
        @test_throws ArgumentError fit_continuation_margin((report, bad), (2, nothing))
        @test_throws ArgumentError apply_continuation_margin(fit, bad)
        @test_throws ArgumentError evaluate_continuation_margin(fit, bad, nothing)
    end
    @test_throws ArgumentError fit_continuation_margin((), ())
    @test_throws ArgumentError evaluate_continuation_margin(fit, (report,), (1, 2))
    @test_throws ArgumentError evaluate_continuation_margin(nothing, report, 1)
    @test_throws ArgumentError apply_continuation_margin(fit, ())
    @test_throws ArgumentError apply_continuation_margin((; min_margin=0), report)
end

@testset "Prepared prompts match full scoring, including duplicate and shared prefixes" begin
    calls = Ref(0)
    function prompt(raw; limit=3)
        logits = reshape(raw, :, 1, 1)
        function advance(id, state)
            calls[] += 1
            return logits, state + 1
        end
        LifeAI._hf_scoring_prompt(advance, [1], nothing, 3, limit, logits, 0)
    end
    prompts = (prompt([3., 0., -30.]), prompt([0., 1., -30.]), prompt([1., 1., -30.]))
    paths = [[3, 2, 1], [1], [1], [2], [3, 2, 2]]
    labels = prepare_hf_candidates(first(prompts), paths)
    for ranking in (:sum, :mean)
        reports = score_hf_continuations(prompts, labels; ranking)
        fit = fit_continuation_margin(first(reports), 3)
        @test fit.ranking === ranking
        expected = apply_continuation_margin(fit, reports)
        @test [d.reason for d in expected] == [:accepted, :low_margin, :tie]
        @test first(expected).best_index == 2
        start = calls[]
        @test apply_continuation_margin(fit, prompts, labels) == expected
        @test apply_continuation_margin(fit, collect(prompts), paths) == expected
        for (p, d) in zip(prompts, expected)
            @test apply_continuation_margin(fit, p, labels) == d
            direct = decide_hf_continuation(p, paths; ranking, min_margin=fit.min_margin)
            @test d == (; direct.best_index, direct.margin, direct.reason)
        end
        @test calls[] == start
        abstain = fit_continuation_margin(first(reports), nothing)
        @test apply_continuation_margin(abstain, prompts, paths) ==
              apply_continuation_margin(abstain, reports)
        short = prompt([0., 0., 0.]; limit=2)
        @test_throws ArgumentError apply_continuation_margin(fit, (first(prompts), short), labels)
        @test_throws ArgumentError apply_continuation_margin(fit, first(prompts), [[1], [1]])
        @test calls[] == start
    end
end

@testset "Signed margin storage keeps extreme thresholds and tied blocks intact" begin
    pair(m) = (; ranking=:sum, results=[(; token_ids=[i], logprob=i == 1 ? 0.0 : -m)
                                        for i in (1, 2, 1)])
    small = nextfloat(0.0)
    large = floatmax(Float64)
    margins = [-0.0, 0.0, small, small, 1.0, nextfloat(1.0), large, large]
    labels = Union{Nothing,Int}[1, nothing, 3, 2, 1, 2, nothing, 1]
    reports = pair.(margins)
    snapshot = deepcopy(reports)
    for order in (1:8, 8:-1:1, [6, 3, 7, 1, 2, 4, 8, 5])
        fit = fit_continuation_margin(reports[order], labels[order]; max_risk=0.5)
        @test fit.min_margin === small
        @test [p.min_margin for p in fit.points] == [large, nextfloat(1.0), 1.0, small]
        @test [p.answered for p in fit.points] == [2, 3, 4, 6]
        @test [p.correct for p in fit.points] == [1, 1, 2, 3]
        @test [p.risk for p in fit.points] == [0.5, 2/3, 0.5, 0.5]
        @test all(p -> p.answer_rate == p.answered / 8, fit.points)
    end
    @test isequal(reports, snapshot)
    @test isempty(fit_continuation_margin(reports[1:2], labels[1:2]).points)
end

@testset "Summary margin decisions preserve abstentions, missing targets and audit rejection" begin
    pair(m) = (; ranking=:sum, results=[(; token_ids=[1], logprob=0.0),
                                       (; token_ids=[2], logprob=-m)])
    fit = fit_continuation_margin(pair(2.0), 1)
    veto = LifeAI.audit_continuation_margin(fit, pair(3.0), 2)
    @test !veto.passed
    reports = view(pair.([0.0, 3.0, 2.0, 0.0, 1.0]), Base.IdentityUnitRange(2:5))
    targets = view([1, 2, 1, nothing, 2, 1], Base.IdentityUnitRange(3:6))
    for policy in (fit, veto, fit_continuation_margin(pair(0.0), 1))
        for (rs, ys) in ((reports, targets), (pair(2.0), nothing), (pair(0.0), 1))
            expected = evaluate_continuation_margin(policy, rs, ys)
            @test isequal(evaluate_continuation_margin(policy, rs, ys; summary_only=true),
                          merge(expected, (; results=nothing)))
        end
        @test_throws ArgumentError evaluate_continuation_margin(policy, pair(0.0), 3; summary_only=true)
    end
    q = evaluate_continuation_margin(fit, reports, targets; summary_only=true)
    @test q.answered == 2 && q.correct == q.errors == 1 && q.risk == q.accuracy == 0.5
    @test isnothing(evaluate_continuation_margin(veto, reports, targets; summary_only=true).risk)
end
