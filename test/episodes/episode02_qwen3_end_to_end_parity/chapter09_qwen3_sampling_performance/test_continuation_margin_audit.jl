using Test
import LifeAI
using LifeAI: ContinuationMarginAudit, fit_continuation_margin, audit_continuation_margin,
    apply_continuation_margin, evaluate_continuation_margin, score_hf_continuations,
    prepare_hf_candidates

@testset "One fixed policy on disjoint audit and evaluation samples" begin
    row(i, score) = (; token_ids=[i], logprob=score)
    pair(gap) = (; ranking=:sum, results=[row(1, 0), row(2, -gap), row(1, 0)])
    fit = fit_continuation_margin(pair(2), 3)
    @test fit.min_margin == 2
    # Ten perfect answers are insufficient, even with many abstentions.
    reports = pair.([fill(3, 10); fill(1, 50); 0])
    targets = [fill(3, 10); fill(nothing, 51)]
    rejected = audit_continuation_margin(fit, reports, targets)
    @test rejected isa ContinuationMarginAudit && rejected.fit === fit
    @test rejected.confidence == 0.95 && rejected.count == 61
    @test rejected.answered == 10 && rejected.errors == 0 && rejected.risk == 0
    @test rejected.upper_risk ≈ 0.2588655508930522
    @test rejected.status === :above_limit && !rejected.passed
    passed = audit_continuation_margin(fit, fill(pair(2), 11), fill(3, 11))
    @test passed.passed && passed.status === :passed
    @test passed.upper_risk ≈ 0.2384041903808526
    @test passed.fit === rejected.fit
    # An unlisted answer counts as an error, but only if an answer was given.
    review = audit_continuation_margin(fit, (pair(3), pair(4), pair(1)), (nothing, 1, nothing))
    @test review.answered == 2 && review.errors == 1 && review.risk == 0.5
    @test review.upper_risk ≈ sqrt(0.95)
    @test !review.passed

    test = pair.((3, 2, 1, 0))
    labels = (2, 3, 1, nothing)
    choices = apply_continuation_margin(rejected, test)
    @test [d.reason for d in choices] == [:audit_rejected, :audit_rejected, :low_margin, :tie]
    @test all(d -> isnothing(d.best_index), choices)
    @test [d.margin for d in choices] == [3, 2, 1, 0]
    @test apply_continuation_margin(rejected, test[1]) == choices[1]
    held = evaluate_continuation_margin(rejected, test, labels)
    @test held.count == 4 && held.answered == held.errors == held.correct == 0
    @test held.answer_rate == 0 && isnothing(held.accuracy) && isnothing(held.risk)
    @test all(r -> !r.correct, held.results)
    @test [r.target_index for r in held.results] == [2, 1, 1, nothing]
    @test apply_continuation_margin(passed, test) == apply_continuation_margin(fit, test)
    @test evaluate_continuation_margin(passed, test, labels) ==
          evaluate_continuation_margin(fit, test, labels)
    @test evaluate_continuation_margin(passed, test[2], 3).correct == 1
    empty!(fit.points)
    @test apply_continuation_margin(rejected, test) == choices
    @test apply_continuation_margin(passed, test[2]).best_index == 1
end

@testset "No threshold, no audit answers and exact equality" begin
    pair(m) = (; ranking=:sum, results=[(; token_ids=[1], logprob=0.0),
                                         (; token_ids=[2], logprob=-m)])
    a, b, tie = pair(1), pair(3), pair(0)
    absent = audit_continuation_margin(fit_continuation_margin(a, 2), b, 1)
    empty = audit_continuation_margin(fit_continuation_margin(b, 1), a, 1)
    @test absent.status === :no_threshold
    @test empty.status === :no_answers
    for policy in (absent, empty)
        @test !policy.passed && policy.answered == policy.errors == 0
        @test isnothing(policy.upper_risk) && isnothing(policy.risk)
        @test apply_continuation_margin(policy, tie).reason === :tie
        @test isnothing(apply_continuation_margin(policy, b).best_index)
    end
    @test apply_continuation_margin(absent, b).reason === :no_threshold
    @test apply_continuation_margin(empty, b).reason === :audit_rejected
    for limit in (prevfloat(0.5), 0.5, nextfloat(0.5))
        fit = fit_continuation_margin(a, 1; max_risk=limit)
        checked = audit_continuation_margin(fit, fill(b, 101), [fill(2, 50); fill(1, 51)];
                                             confidence=1//2)
        @test checked.upper_risk == 0.5
        @test checked.passed == (limit >= 0.5)
    end
    allwrong = audit_continuation_margin(fit_continuation_margin(a, 1; max_risk=1), b, 2)
    @test allwrong.passed && allwrong.upper_risk == 1
    zero = audit_continuation_margin(fit_continuation_margin(a, 1; max_risk=0), b, 1;
                                     confidence=nextfloat(0.0))
    @test !zero.passed && zero.upper_risk === nextfloat(0.0)
end

@testset "Validation even for rejected questions" begin
    valid = (; ranking=:sum, results=[(; token_ids=[i], logprob=-i) for i in 1:2])
    fit = fit_continuation_margin(valid, 2)
    for confidence in (false, true, 0, 1, -1, 2, "0.95", nothing, NaN, Inf, -Inf)
        @test_throws ArgumentError audit_continuation_margin(fit, valid, 1; confidence)
    end
    audit = audit_continuation_margin(fit, valid, 1)
    @test_throws ArgumentError audit_continuation_margin(audit, valid, 1)
    @test_throws ArgumentError audit_continuation_margin((; fit), valid, 1)
    @test_throws ArgumentError audit_continuation_margin(fit, (), ())
    @test_throws ArgumentError audit_continuation_margin(fit, (valid,), (1, 2))
    for label in (0, true, 3, 1.0)
        @test_throws ArgumentError audit_continuation_margin(fit, valid, label)
        @test_throws ArgumentError evaluate_continuation_margin(audit, valid, label)
    end
    for bad in (nothing, merge(valid, (; indices=[1, 2])),
                (; ranking=:mean, results=[(; token_ids=[i], mean_logprob=-i) for i in 1:2]))
        @test_throws ArgumentError audit_continuation_margin(fit, (valid, bad), (1, nothing))
        @test_throws ArgumentError apply_continuation_margin(audit, bad)
        @test_throws ArgumentError evaluate_continuation_margin(audit, bad, nothing)
    end
end

@testset "Prepared prompt decisions always honor the audit" begin
    prompt(gap) = LifeAI._hf_scoring_prompt(nothing, [1], nothing, 2, 1,
                                             reshape([gap, 0.0], 2, 1, 1), 0)
    prompts = (prompt(4.0), prompt(2.0), prompt(0.5), prompt(0.0))
    labels = prepare_hf_candidates(prompts[1], [[1], [2], [1]])
    for ranking in (:sum, :mean)
        reports = score_hf_continuations(prompts, labels; ranking)
        fit = fit_continuation_margin(reports[2], 3)
        for label in (1, 2)
            audit = audit_continuation_margin(fit, fill(reports[1], 12), fill(label, 12))
            expected = apply_continuation_margin(audit, reports)
            @test audit.passed == (label == 1)
            @test first(expected).reason === (audit.passed ? :accepted : :audit_rejected)
            @test apply_continuation_margin(audit, prompts, labels) == expected
            @test [apply_continuation_margin(audit, p, labels) for p in prompts] == expected
        end
    end
end
