using Test
import LifeAI
using LifeAI: fit_continuation_margin, audit_continuation_margin, fit_continuation_set,
    ContinuationTriage, fit_continuation_triage, apply_continuation_triage,
    evaluate_continuation_triage, score_hf_continuations, prepare_hf_candidates

@testset "Only audited non-answers calibrate the fallback" begin
    report(scores...) = (; ranking=:sum,
        results=[(; token_ids=[i], logprob=s) for (i, s) in enumerate(scores)])
    fit = fit_continuation_margin(report(-2, 0), 2)
    audit = audit_continuation_margin(fit, fill(report(-3, 0), 12), fill(2, 12))
    @test audit.passed
    strong = report(-9, -9, -7, 0)
    close = report(-7, -1, -7, 0)
    narrow = report(-7, -1.5, -7, 0)
    tied = report(0, 0, 0, 0)
    triple = report(0, -8, 0, 0)
    # An accepted question would change both the rank and threshold.
    policy = fit_continuation_triage(audit, (strong, close), (1, 2); coverage=0.5)
    @test policy isa ContinuationTriage && policy.audit === audit
    @test policy.count == 2 && policy.calibration_count == 1
    @test policy.coverage == 0.5 && policy.temperature == 1
    @test policy.calibration == fit_continuation_set(close, 2; coverage=0.5)
    @test fit_continuation_triage(audit, [close, strong], [2, nothing];
                                  coverage=0.5).calibration == policy.calibration
    reports = [strong, close, narrow, tied, triple]
    original = deepcopy(reports)
    rows = apply_continuation_triage(policy, reports)
    @test reports == original
    @test [r.action for r in rows] == [:answer, :shortlist, :review, :review, :shortlist]
    @test [r.reason for r in rows] == [:accepted, :low_margin, :low_margin, :tie, :tie]
    @test [r.indices for r in rows] == [[4], [2, 4], Int[], Int[], [1, 3, 4]]
    @test all(r -> keys(r) == (:action, :reason, :indices), rows)
    @test apply_continuation_triage(policy, close) == rows[2]
    @test apply_continuation_triage(policy, Tuple(reports)) == rows
    q = evaluate_continuation_triage(policy, reports, (4, 3, 4, 2, 1))
    @test q.count == 5 && q.answered == q.correct == 1 && q.errors == q.risk == 0
    @test q.shortlisted == 2 && q.shortlist_hits == 1 && q.reviewed == 2
    @test q.shortlist_coverage == 0.5 && q.mean_shortlist_size == 2.5
    @test [r.hit for r in q.results] == [true, false, nothing, nothing, true]
    @test [r.target_index for r in q.results] == [4, 3, 4, 2, 1]
    missing = evaluate_continuation_triage(policy, reports, fill(nothing, 5))
    @test missing.errors == missing.risk == 1
    @test missing.shortlist_hits == missing.shortlist_coverage == 0
    @test all(r -> isnothing(r.target_index), missing.results)
    @test [r.indices for r in missing.results] == [r.indices for r in rows]
    @test evaluate_continuation_triage(policy, close, 2).shortlist_hits == 1

    # If every calibration question was accepted, no threshold is available.
    empty = fit_continuation_triage(audit, strong, 4)
    @test empty.calibration_count == 0 && isnothing(empty.calibration)
    @test apply_continuation_triage(empty, strong) == rows[1]
    @test apply_continuation_triage(empty, close).action === :review
    # A full prediction set cannot narrow the choices.
    allset = fit_continuation_triage(audit, close, 2; coverage=1)
    @test isinf(allset.calibration.threshold)
    @test apply_continuation_triage(allset, strong) == rows[1]
    @test apply_continuation_triage(allset, close).action === :review
end

@testset "Singleton suppression and first-occurrence indices" begin
    row(i, value) = (; token_ids=[i], logprob=value)
    report(xs...) = (; ranking=:sum, results=collect(xs))
    margin = report(row(1, -2), row(2, 0))
    fit = fit_continuation_margin(margin, 2)
    audit = audit_continuation_margin(fit, margin, 1)
    @test !audit.passed && audit.status === :above_limit
    unique3 = report(row(1, -2), row(2, 0), row(3, -7))
    dup = report(row(1, -2), row(1, -2), row(2, 0), row(3, -7), row(2, 0))
    policy = fit_continuation_triage(audit, dup, 2; coverage=0.5)
    @test policy.calibration == fit_continuation_set(unique3, 1; coverage=0.5)
    @test apply_continuation_triage(policy, dup) ==
          (; action=:shortlist, reason=:audit_rejected, indices=[1, 3])
    @test apply_continuation_triage(policy, margin).action === :review
    onlytwo = report(row(1, -2), row(2, 0), row(1, -2))
    @test apply_continuation_triage(policy, onlytwo).indices == Int[]
    decisions = apply_continuation_triage(policy, (dup, dup))
    empty!(decisions[1].indices)
    @test decisions[2].indices == [1, 3]
    q = evaluate_continuation_triage(policy, (dup, dup), (2, 5))
    @test [r.target_index for r in q.results] == [1, 3]
    @test q.shortlist_hits == 2 && q.answered == 0 && isnothing(q.risk)
    single = fit_continuation_triage(audit, dup, 5; coverage=0.5)
    @test LifeAI.continuation_prediction_set(single.calibration, dup).indices == [3]
    @test apply_continuation_triage(single, dup) ==
          (; action=:review, reason=:audit_rejected, indices=Int[])
    all_review = evaluate_continuation_triage(single, dup, 5)
    @test all_review.reviewed == 1 && isnothing(all_review.results[1].hit)
    @test isnothing(all_review.mean_shortlist_size) && isnothing(all_review.shortlist_coverage)
    nofit = fit_continuation_margin(margin, 1)
    blocked = fit_continuation_triage(audit_continuation_margin(nofit, margin, 2),
                                      dup, 2; coverage=0.5)
    @test apply_continuation_triage(blocked, dup).reason === :no_threshold
end

@testset "Validate all stages and respect the ranking" begin
    valid = (; ranking=:sum, results=[(; token_ids=[i], logprob=-i,
                                        mean_logprob=-i) for i in 1:3])
    fit = fit_continuation_margin(valid, 1)
    audit = audit_continuation_margin(fit, valid, 2)
    policy = fit_continuation_triage(audit, valid, 1)
    @test_throws ArgumentError fit_continuation_triage(fit, valid, 1)
    @test_throws ArgumentError fit_continuation_triage(audit, valid, nothing)
    @test_throws ArgumentError fit_continuation_triage(audit, (), ())
    @test_throws ArgumentError fit_continuation_triage(audit, (valid,), (1, 1))
    @test_throws ArgumentError evaluate_continuation_triage(policy, (), ())
    @test_throws ArgumentError apply_continuation_triage(policy, [])
    for x in (false, NaN, Inf, 0.0, -1, "1", nothing)
        @test_throws ArgumentError fit_continuation_triage(audit, valid, 1; coverage=x)
        @test_throws ArgumentError fit_continuation_triage(audit, valid, 1; temperature=x)
    end
    @test_throws ArgumentError fit_continuation_triage(audit, valid, 1; coverage=nextfloat(1.0))
    for bad in (nothing, merge(valid, (; ranking=:mean)), merge(valid, (; indices=[1, 2, 3])),
                merge(valid, (; results=valid.results[1:1])))
        @test_throws ArgumentError fit_continuation_triage(audit, (valid, bad), [1, 1])
        @test_throws ArgumentError evaluate_continuation_triage(policy, bad, nothing)
        @test_throws ArgumentError apply_continuation_triage(policy, bad)
    end
    for t in (0, 4, false, 1.0)
        @test_throws ArgumentError fit_continuation_triage(audit, valid, t)
        @test_throws ArgumentError evaluate_continuation_triage(policy, valid, t)
    end
end

@testset "Batched prepared prompts match complete reports" begin
    function make_prompt(gap)
        logits = reshape([0., -gap, -7., -7.], 4, 1, 1)
        LifeAI._hf_scoring_prompt(nothing, [1], nothing, 4, 1, logits, 0)
    end
    prompts = make_prompt.((2.0, 1.0, 0.0, 3.0))
    labels = prepare_hf_candidates(first(prompts), [[3], [2], [1], [1], [4]])
    for ranking in (:sum, :mean)
        reports = score_hf_continuations(prompts, labels; ranking)
        fit = fit_continuation_margin(first(reports), 4)
        for t in (1, 4)
            audit = audit_continuation_margin(fit, fill(last(reports), 12), fill(t, 12))
            policy = fit_continuation_triage(audit, reports[2], 2; coverage=0.5)
            choices = apply_continuation_triage(policy, reports)
            @test apply_continuation_triage(policy, prompts, labels) == choices
            @test [apply_continuation_triage(policy, p, labels) for p in prompts] == choices
            @test choices[2] == (; action=:shortlist, reason=:low_margin, indices=[2, 3])
            @test first(choices).action === (audit.passed ? :answer : :review)
        end
    end
end

@testset "Summary routing counts only visible hints without retaining mutable selections" begin
    report(scores...) = (; ranking=:sum, results=[(; token_ids=[i], logprob=scores[i])
                                                  for i in (1, 2, 3, 4, 2)])
    answer = report(0, -3, -7, -7)
    hint = report(0, -1, -7, -7)
    review = report(0, 0, 0, 0)
    fit = fit_continuation_margin(answer, 1)
    audit = audit_continuation_margin(fit, fill(answer, 20), fill(1, 20))
    policy = fit_continuation_triage(audit, hint, 5; coverage=0.5)
    veto = LifeAI.audit_continuation_shortlists(policy, hint, 3)
    @test audit.passed && !veto.passed
    reports = view([review, answer, hint, review, hint, answer], Base.IdentityUnitRange(2:6))
    targets = view([1, 1, 1, 5, nothing, nothing, 2], Base.IdentityUnitRange(3:7))
    for rule in (policy, veto)
        for (rs, ys) in ((reports, targets), (answer, nothing), (review, 2), (hint, 5))
            full = evaluate_continuation_triage(rule, rs, ys)
            @test isequal(evaluate_continuation_triage(rule, rs, ys; summary_only=true),
                          merge(full, (; results=nothing)))
        end
        @test_throws ArgumentError evaluate_continuation_triage(rule, review, 6; summary_only=true)
    end
    shown = evaluate_continuation_triage(policy, reports, targets; summary_only=true)
    hidden = evaluate_continuation_triage(veto, reports, targets; summary_only=true)
    @test shown.answered == hidden.answered == 2 && shown.errors == hidden.errors == 1
    @test shown.shortlisted == 2 && shown.shortlist_hits == shown.reviewed == 1
    @test shown.shortlist_coverage == 0.5 && shown.mean_shortlist_size == 2
    @test hidden.reviewed == 3 && hidden.shortlisted == 0
    @test hidden.shortlist_coverage === hidden.mean_shortlist_size === nothing
end
