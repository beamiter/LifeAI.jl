# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter216ShortlistAudit
using Test
import LifeAI

report(scores...) = (; ranking=:sum,
    results=[(; token_ids=[i], logprob=Float64(s)) for (i, s) in enumerate(scores)])

# Test the decision at the proposed limit directly, without inverting a beta CDF.
cdf(n, m, p) = sum(i -> binomial(n, i) * p^i * (1 - p)^(n - i), 0:m)

@testset "Count-only audits reuse scratch across small multiple-choice questions" begin
    fit = LifeAI.fit_continuation_margin(report(-2, 0), 2)
    answer = report(-8, -8, -8, 0)
    audit = LifeAI.audit_continuation_margin(fit, fill(answer, 12), fill(4, 12))
    policy = LifeAI.fit_continuation_triage(audit, report(-8, -1.2, -8, 0), 2; coverage=0.5)
    reports = repeat([answer, report(-8, -1, -8, 0), report(0, 0, 0, 0)], 4096)
    # All visible predictions miss. The endpoint bound of one isolates
    # per-row processing from numerical work on the binomial quantile.
    targets = fill(nothing, length(reports))
    margin = LifeAI.audit_continuation_margin(fit, reports, targets)
    hints = LifeAI.audit_continuation_shortlists(policy, reports, targets)
    @test margin.answered == margin.errors == hints.shortlisted == hints.misses == 4096
    answer_bytes = @allocated LifeAI.audit_continuation_margin(fit, reports, targets)
    hint_bytes = @allocated LifeAI.audit_continuation_shortlists(policy, reports, targets)
    @test max(answer_bytes, hint_bytes) < 16 * length(reports)
end

@testset "Only displayed shortlists count towards the binomial audit" begin
    fit = LifeAI.fit_continuation_margin(report(-2, 0), 2)
    margin = LifeAI.audit_continuation_margin(fit, fill(report(-3, 0), 12), fill(2, 12))
    policy = LifeAI.fit_continuation_triage(margin, report(-8, -1.2, -8, 0), 2; coverage=0.5)
    # Both shortlists include choice 2 and exclude 3. Mix in a wrong automatic
    # answer, a suppressed singleton and a full set, none of which should count.
    pair, triple = report(-8, -1, -8, 0), report(0, 0, -8, 0)
    noise = [report(-8, -8, -8, 0), report(0, -1.8, -8, -8), report(0, 0, 0, 0)]
    rows = LifeAI.apply_continuation_triage(policy, [noise..., pair, triple])
    @test [r.indices for r in rows] == [[4], Int[], Int[], [2, 4], [1, 2, 4]]

    held = [report(0, -4, -4, -4), report(0, -9, -1, -9), report(0, -9, 0, 0),
            report(-9, -9, 0, -1.7), report(-5, -5, -5, 0)]
    labels = [1, 3, 2, 1, 2]
    original = LifeAI.apply_continuation_triage(policy, held)
    before = LifeAI.evaluate_continuation_triage(policy, held, labels)
    @test before.answered == before.shortlisted == 2 && before.reviewed == 1
    @test before.errors == before.shortlist_hits == 1
    blocked = (; action=:review, reason=:shortlist_rejected, indices=Int[])

    # At the default settings 28 perfect lists are insufficient, 29 suffice.
    # With 1 miss in 3 at 50% confidence the upper bound equals 0.5 exactly.
    for n in (0, 1, 3, 8, 28, 29), m in 0:n
        reports = [noise; [isodd(i) ? pair : triple for i in 1:n]]
        targets = [1; 3; 3; fill(3, m); fill(2, n - m)]
        for (limit, confidence) in ((0.1, 0.95), (0.5, 0.5), (1.0, 0.95))
            audit = LifeAI.audit_continuation_shortlists(policy, reports, targets;
                                                          max_miss=limit, confidence)
            # When all lists miss, the endpoint is exactly 1 by convention.
            pass = n > 0 && (m == n ? limit == 1 : cdf(n, m, limit) <= 1 - confidence)
            @test (audit.count, audit.shortlisted, audit.misses) == (n + 3, n, m)
            @test audit.passed == pass
            @test audit.status === (n == 0 ? :no_shortlists : pass ? :passed : :above_limit)
            if n == 0
                @test isnothing(audit.upper_miss) && isnothing(audit.miss_rate)
            else
                @test audit.miss_rate == m / n
                if m == n
                    @test audit.upper_miss == 1.0
                else
                    @test cdf(n, m, audit.upper_miss) ≈ 1 - confidence atol=1e-12
                end
            end

            expected = [!pass && r.action === :shortlist ? blocked : r for r in original]
            @test LifeAI.apply_continuation_triage(audit, held) == expected
            after = LifeAI.evaluate_continuation_triage(audit, held, labels)
            if pass
                @test after == before
            else
                results = [r.action === :shortlist ?
                           (; blocked..., r.target_index, hit=nothing) : r for r in before.results]
                @test after == merge(before, (; shortlisted=0, shortlist_hits=0,
                    shortlist_coverage=nothing, mean_shortlist_size=nothing, reviewed=3, results))
            end
        end
    end
end
end
