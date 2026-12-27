# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter215ContinuationTriage
using Test
using Random: Xoshiro, shuffle!
import LifeAI

function sample(rng, ranking, n)
    return map(1:n) do i
        width = rand(rng, 2:8)
        scores = Float64.(rand(rng, -12:0, width))
        # Force some clear winners and ties under either scoring rule.
        if i % 4 in (1, 2)
            fill!(scores, -12.0)
            scores[1] = 0.0
            i % 4 == 1 && (scores[2] = 0.0)
        end
        order = shuffle!(rng, [1:width; 1:width])
        rows = map(order) do j
            token_ids = fill(j, mod1(j, 3))
            (; token_ids, logprob=scores[j], mean_logprob=scores[j] / length(token_ids))
        end
        (; ranking, results=rows)
    end
end

# Compose the older APIs directly. Only the non-answers can contribute
# scores to the set threshold, even when a rejected margin is very large.
function reference_choice(audit, calibration, report)
    (; reason, best_index) = LifeAI.apply_continuation_margin(audit, report)
    if !isnothing(best_index)
        return (; action=:answer, reason, indices=[best_index])
    end
    if !isnothing(calibration)
        indices = LifeAI.continuation_prediction_set(calibration, report).indices
        width = length(unique(r.token_ids for r in report.results))
        if 2 <= length(indices) < width
            return (; action=:shortlist, reason, indices)
        end
    end
    return (; action=:review, reason, indices=Int[])
end

function reference_evaluation(choices, reports, labels)
    results = map(choices, reports, labels) do choice, report, label
        rows = report.results
        target_index = isnothing(label) ? nothing :
            findfirst(r -> r.token_ids == rows[label].token_ids, rows)
        hit = choice.action === :review ? nothing : target_index in choice.indices
        (; choice..., target_index, hit)
    end
    answers = filter(r -> r.action === :answer, results)
    lists = filter(r -> r.action === :shortlist, results)
    reviewed = count(r -> r.action === :review, results)
    answered, shortlisted = length(answers), length(lists)
    correct, shortlist_hits = count(r -> r.hit, answers), count(r -> r.hit, lists)
    errors = answered - correct
    risk = isempty(answers) ? nothing : errors / answered
    shortlist_coverage = isempty(lists) ? nothing : shortlist_hits / shortlisted
    mean_shortlist_size = isempty(lists) ? nothing : sum(r -> length(r.indices), lists) / shortlisted
    return (; count=length(results), answered, correct, errors, risk, shortlisted,
            shortlist_hits, shortlist_coverage, mean_shortlist_size, reviewed, results)
end

@testset "Audited routing matches separately calibrated sets on declined questions" begin
    rng = Xoshiro(215)
    for ranking in (:sum, :mean)
        pair(m) = (; ranking, results=[(; token_ids=[i], logprob=s, mean_logprob=s)
                                      for (i, s) in enumerate((0.0, -m))])
        fit = LifeAI.fit_continuation_margin(pair(2.0), 1)
        train, test = sample(rng, ranking, 37), sample(rng, ranking, 51)
        # The last row is always a repeated token sequence.
        labels = [i % 5 == 0 ? nothing : length(r.results) for (i, r) in enumerate(test)]
        for pass in (false, true)
            audit = LifeAI.audit_continuation_margin(fit, pair.(3.0:14.0), fill(pass ? 1 : 2, 12))
            @test audit.passed == pass
            decisions = LifeAI.apply_continuation_margin(audit, train)
            declined = findall(d -> isnothing(d.best_index), decisions)
            targets = [i in declined ? length(r.results) : nothing for (i, r) in enumerate(train)]
            for (coverage, temperature) in ((0.25, 0.01), (0.5, 1.0), (0.9, 4.0), (1.0, 1.0))
                calibration = LifeAI.fit_continuation_set(train[declined], targets[declined];
                                                          coverage, temperature)
                policy = LifeAI.fit_continuation_triage(audit, train, targets; coverage, temperature)
                @test policy.calibration_count == length(declined)
                @test policy.calibration == calibration
                choices = [reference_choice(audit, calibration, r) for r in test]
                @test LifeAI.apply_continuation_triage(policy, test) == choices
                @test LifeAI.evaluate_continuation_triage(policy, test, labels) ==
                      reference_evaluation(choices, test, labels)
            end
        end
    end
end
end
