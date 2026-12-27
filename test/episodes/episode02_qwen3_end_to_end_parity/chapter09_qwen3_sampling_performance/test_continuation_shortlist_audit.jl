module ShortlistAuditTests

using Test
import LifeAI
using LifeAI: fit_continuation_margin, audit_continuation_margin, fit_continuation_triage,
              apply_continuation_triage, evaluate_continuation_triage,
              ContinuationShortlistAudit, audit_continuation_shortlists

report(values...) = (; ranking=:sum, results=[(; token_ids=[i], logprob=s, mean_logprob=s)
                                              for (i, s) in enumerate(values)])

function fixture()
    fit = fit_continuation_margin(report(-2, 0), 2)
    answer = report(-3, -4, -4, 0)
    margin = audit_continuation_margin(fit, fill(answer, 12), fill(4, 12))
    calibration = report(-7, -1, -7, 0)
    policy = fit_continuation_triage(margin, calibration, 2; coverage=0.5)
    hint = report(-8, -1, -8, 0)
    review = report(-9, -1.5, -9, 0)
    return (; policy, answer, hint, review)
end

@testset "The answer and shortlist audits have distinct denominators" begin
    (; policy, answer, hint, review) = fixture()
    held = (answer, hint, review)
    choices = apply_continuation_triage(policy, held)
    @test [r.action for r in choices] == [:answer, :shortlist, :review]
    @test choices[2].indices == [2, 4]
    samples = [answer, hint, hint, review, hint]
    original = deepcopy(samples)
    # The incorrect automatic answer and full review contribute no misses.
    audit = audit_continuation_shortlists(policy, samples, [1, 4, 2, 1, nothing])
    @test audit isa ContinuationShortlistAudit && audit.policy === policy
    @test audit.count == 5 && audit.shortlisted == 3 && audit.misses == 1
    @test audit.miss_rate == 1/3 && audit.upper_miss ≈ 0.8646496378284162
    @test audit.max_miss == 0.1 && audit.confidence == 0.95
    @test audit.status === :above_limit && !audit.passed
    @test samples == original
    after = apply_continuation_triage(audit, held)
    @test after[1] == choices[1] && after[3] == choices[3]
    @test after[2] == (; action=:review, reason=:shortlist_rejected, indices=Int[])
    @test apply_continuation_triage(policy, held) == choices
    q = evaluate_continuation_triage(audit, held, (1, 4, 1))
    @test q.answered == q.errors == q.risk == 1
    @test q.shortlisted == q.shortlist_hits == 0 && q.reviewed == 2
    @test isnothing(q.shortlist_coverage) && isnothing(q.mean_shortlist_size)
    @test q.results[2] == (; after[2]..., target_index=4, hit=nothing)
    @test evaluate_continuation_triage(audit, hint, nothing).results[1].indices == Int[]

    none = audit_continuation_shortlists(policy, (answer, review), (nothing, 1); max_miss=1)
    @test !none.passed && none.status === :no_shortlists
    @test none.shortlisted == none.misses == 0
    @test isnothing(none.upper_miss) && isnothing(none.miss_rate)
    @test apply_continuation_triage(none, held) == after
    @test audit_continuation_shortlists(policy, hint, nothing).upper_miss == 1

    # 13 eligible hints and one miss, even if the other 27 labels are correct.
    data = [fill(answer, 27); fill(hint, 13)]
    labels = [fill(4, 39); 1]
    small = audit_continuation_shortlists(policy, data, labels)
    @test small.miss_rate == 1/13 < small.max_miss < small.upper_miss
    @test small.upper_miss ≈ 0.31633976476272974 && !small.passed
    equal = audit_continuation_shortlists(policy, data, labels; max_miss=small.upper_miss)
    @test equal.passed && equal.status === :passed
    @test apply_continuation_triage(equal, held) == choices
    @test evaluate_continuation_triage(equal, held, (1, 4, 2)) ==
          evaluate_continuation_triage(policy, held, (1, 4, 2))
end

@testset "Variable candidate counts and independent result vectors" begin
    (; policy, answer, hint, review) = fixture()
    wide = report(0, -9, -9, 0, -9, -9, -9, -9, 0)
    dup = merge(wide, (; results=[wide.results; wide.results[4]]))
    binary = report(0, 0)
    data = [dup, binary, answer, hint, review, dup]
    targets = [10, 1, nothing, nothing, 3, 9]
    rows = evaluate_continuation_triage(policy, data, targets).results
    @test [r.indices for r in rows] == [[1, 4, 9], Int[], [4], [2, 4], Int[], [1, 4, 9]]
    @test [r.hit for r in rows] == [true, nothing, false, false, nothing, true]
    @test rows[1].target_index == 4
    empty!(rows[1].indices)
    push!(rows[2].indices, 1)
    @test rows[6].indices == [1, 4, 9] && isempty(rows[5].indices)

    # The same target may be absent on an answer but must exist when
    # calibrating a declined question, including on non-one-based views.
    reports = view(data, Base.IdentityUnitRange(3:4))
    labels = view([1, nothing, 2], Base.IdentityUnitRange(2:3))
    fit = fit_continuation_triage(policy.audit, reports, labels; coverage=0.5)
    @test fit.calibration == fit_continuation_triage(policy.audit, hint, 2; coverage=0.5).calibration
    @test_throws ArgumentError fit_continuation_triage(policy.audit, reports, [4, nothing])

    veto = audit_continuation_shortlists(policy, data, targets)
    @test !veto.passed && veto.shortlisted == 3 && veto.misses == 1
    held = evaluate_continuation_triage(veto, data, targets)
    @test held.answered == held.errors == 1 && held.reviewed == 5
    @test [r.indices for r in held.results] == [Int[], Int[], [4], Int[], Int[], Int[]]
    @test_throws ArgumentError evaluate_continuation_triage(veto, [answer, hint], [4, 5])
end

@testset "Duplicate targets and validation of all sample rows" begin
    (; policy, answer, hint, review) = fixture()
    dup = merge(hint, (; results=[hint.results; hint.results[2]]))
    audit = audit_continuation_shortlists(policy, dup, 5; confidence=0.5, max_miss=0.5)
    @test audit.passed && audit.upper_miss == 0.5 && audit.misses == 0
    @test apply_continuation_triage(audit, dup).indices == [2, 4]
    @test evaluate_continuation_triage(audit, dup, 5).results[1].target_index == 2
    @test_throws ArgumentError audit_continuation_shortlists(audit, dup, 5)
    @test_throws ArgumentError audit_continuation_shortlists(policy.audit, dup, 5)
    @test_throws ArgumentError audit_continuation_shortlists(policy, (), ())
    @test_throws ArgumentError audit_continuation_shortlists(policy, (hint,), (1, 2))
    for x in (true, NaN, Inf, -1, nextfloat(1.0), "0.9", nothing)
        @test_throws ArgumentError audit_continuation_shortlists(policy, hint, 1; max_miss=x)
        @test_throws ArgumentError audit_continuation_shortlists(policy, hint, 1; confidence=x)
    end
    for c in (0, 1)
        @test_throws ArgumentError audit_continuation_shortlists(policy, hint, 1; confidence=c)
    end
    for row in (answer, hint, review)
        for t in (false, 0, 5, 1.0)
            @test_throws ArgumentError audit_continuation_shortlists(policy, (hint, row), (4, t))
        end
        @test_throws ArgumentError audit_continuation_shortlists(policy, merge(row, (; ranking=:mean)), 1)
        @test_throws ArgumentError audit_continuation_shortlists(policy, merge(row, (; indices=[1, 2])), 1)
    end
end

@testset "Audited single and batched scoring do not release rejected hints" begin
    function prompt(gap)
        logits = reshape([0., -gap, -7., -7.], 4, 1, 1)
        LifeAI._hf_scoring_prompt(nothing, [1], nothing, 4, 1, logits, 0)
    end
    prompts = prompt.((2.0, 1.0, 0.0, 3.0))
    labels = LifeAI.prepare_hf_candidates(first(prompts), [[3], [2], [1], [1], [4]])
    for ranking in (:sum, :mean)
        reports = LifeAI.score_hf_continuations(prompts, labels; ranking)
        fit = fit_continuation_margin(first(reports), 4)
        margin = audit_continuation_margin(fit, fill(last(reports), 12), fill(4, 12))
        policy = fit_continuation_triage(margin, reports[2], 2; coverage=0.5)
        for target in (1, 4)
            audit = audit_continuation_shortlists(policy, fill(reports[2], 29), fill(target, 29))
            @test audit.passed == (target == 4)
            choices = apply_continuation_triage(audit, reports)
            @test apply_continuation_triage(audit, prompts, labels) == choices
            @test [apply_continuation_triage(audit, p, labels) for p in prompts] == choices
            @test first(choices).action === :answer
            @test choices[2].indices == (audit.passed ? [2, 3] : Int[])
            @test choices[2].reason === (audit.passed ? :low_margin : :shortlist_rejected)
        end
    end
end

end
