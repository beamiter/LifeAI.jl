# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter213ContinuationMargin
using Test
using Random: Xoshiro, shuffle!
import LifeAI

# Rank each question independently by sorting the first occurrence of every
# token sequence. A later duplicate can still be the supplied correct answer.
function reference_row(report, target)
    rows = report.results
    score(i) = report.ranking === :sum ? rows[i].logprob : rows[i].mean_logprob
    order = unique(i -> rows[i].token_ids, eachindex(rows))
    sort!(order; by=score, rev=true)
    winner = first(order)
    margin = score(winner) - score(order[2])
    target_index = isnothing(target) ? nothing :
        findfirst(r -> r.token_ids == rows[target].token_ids, rows)
    return (; winner, margin, target_index)
end

function reference_summary(rows, threshold)
    accepted = filter(r -> !iszero(r.margin) && !isnothing(threshold) && r.margin >= threshold, rows)
    answered = length(accepted)
    correct = count(r -> r.winner == r.target_index, accepted)
    errors = answered - correct
    return (; answered, correct, errors, answer_rate=answered / length(rows),
            risk=iszero(answered) ? nothing : errors / answered,
            accuracy=iszero(answered) ? nothing : correct / answered)
end

matches(actual, expected) = all(k -> getproperty(actual, k) == expected[k], keys(expected))

function check_policy(reports, targets, max_risk; held_out=(reports, targets))
    train = reference_row.(reports, targets)
    # Rescan the whole calibration set at every distinct positive margin.
    thresholds = sort(unique([r.margin for r in train if r.margin > 0]); rev=true)
    points = [(; min_margin=m, reference_summary(train, m)...) for m in thresholds]
    feasible = filter(p -> p.risk <= max_risk, points)
    cutoff = isempty(feasible) ? nothing : last(feasible).min_margin
    fit = LifeAI.fit_continuation_margin(reports, targets; max_risk)
    @test fit.min_margin === cutoff
    @test length(fit.points) == length(points) && all(matches.(fit.points, points))

    test = reference_row.(held_out...)
    quality = LifeAI.evaluate_continuation_margin(fit, held_out...)
    predictions = LifeAI.apply_continuation_margin(fit, first(held_out))
    @test quality.count == length(quality.results) == length(predictions) == length(test)
    @test matches(quality, reference_summary(test, cutoff))
    @test all(eachindex(test)) do i
        (; winner, margin, target_index) = test[i]
        reason = iszero(margin) ? :tie : isnothing(cutoff) ? :no_threshold :
                 margin < cutoff ? :low_margin : :accepted
        best_index = reason === :accepted ? winner : nothing
        correct = reason === :accepted && winner == target_index
        prediction = (; best_index, margin, reason)
        matches(predictions[i], prediction) &&
            matches(quality.results[i], (; prediction..., target_index, correct))
    end
    return fit
end

function random_batch(rng, ranking, count)
    reports = map(1:count) do _
        n = rand(rng, 2:8)
        scores = Float64.(rand(rng, -12:0, n))
        order = shuffle!(rng, [1:n; rand(rng, 1:n, n)])
        push!(order, rand(rng, order))
        rows = map(order) do i
            token_ids = fill(i, mod1(i, 3))
            (; token_ids, logprob=scores[i], mean_logprob=scores[i] / length(token_ids))
        end
        (; ranking, results=rows)
    end
    targets = [i % 5 == 0 ? nothing : length(r.results) for (i, r) in enumerate(reports)]
    return reports, targets
end

@testset "Brute-force margin selection and held-out predictions" begin
    rng = Xoshiro(213)
    for ranking in (:sum, :mean), n in (3, 17, 51)
        train = random_batch(rng, ranking, n)
        held_out = random_batch(rng, ranking, 23)
        for risk in (0.0, 0.25, 2/3, 1.0)
            check_policy(train..., risk; held_out)
        end
    end
end

pair(gap) = (; ranking=:sum, results=[(; token_ids=[1], logprob=0.0),
                                     (; token_ids=[2], logprob=-Float64(gap))])

@testset "Equal margins enter together and risk can fall below the limit again" begin
    reports = pair.([6, 5, 5, 4, 4, 3, 3, 0])
    targets = [1, 1, 2, 1, 1, 2, nothing, 1]
    fit = check_policy(reports, targets, 1/5)
    @test [p.risk for p in fit.points] == [0, 1/3, 1/5, 3/7]
    @test fit.min_margin == 4.0
    @test check_policy(reports, targets, prevfloat(1/5)).min_margin == 6.0
    @test check_policy(reverse(reports), reverse(targets), 1/5).points == fit.points
    @test isnothing(check_policy(reports, fill(nothing, 8), prevfloat(1.0)).min_margin)
    @test isempty(check_policy([pair(0)], [1], 1.0).points)
end

@testset "Adjacent Float64 thresholds and a subnormal lead" begin
    gaps = [floatmax(Float64), nextfloat(1.0), 1.0, prevfloat(1.0), nextfloat(0.0), 0.0]
    reports, targets = pair.(gaps), [1, 1, 2, 2, 2, 1]
    @test check_policy(reports, targets, prevfloat(1/3)).min_margin == nextfloat(1.0)
    @test check_policy(reports, targets, 1/3).min_margin == 1.0
    @test check_policy(reports, targets, 1.0).min_margin == nextfloat(0.0)
end

@testset "One distinct threshold per calibration question" begin
    n = 16_384
    targets = [i > n ÷ 2 ? 1 : 2 for i in 1:n]
    fit = LifeAI.fit_continuation_margin(pair.(1:n), targets; max_risk=1/3)
    @test length(fit.points) == n
    @test fit.min_margin == n ÷ 4 + 1
    @test all(1:n) do i
        p = fit.points[i]
        p.min_margin == n - i + 1 && p.answered == i && p.correct == min(i, n ÷ 2)
    end
end

@testset "Exact search and full scoring agree on multi-token answers" begin
    rng = Xoshiro(213)
    for ranking in (:mean, :sum), _ in 1:128
        paths = [rand(rng, 1:7, rand(rng, 1:5)) for _ in 1:rand(rng, 4:20)]
        append!(paths, [[1], [1], [2]])
        logits = randn(rng, 7, 1, 7)
        advance(id, state) = (logits[:, :, id:id], state + 1)
        prompt = LifeAI._hf_scoring_prompt(advance, [1], nothing, 7, 5, logits[:, :, 1:1], 0)
        full = LifeAI.score_hf_continuations(prompt, paths; ranking)
        # Put the threshold exactly on the exhaustive margin. Even a small
        # score difference in the pruned search could change the decision.
        fit = LifeAI.fit_continuation_margin(full, full.best_index; max_risk=0)
        expected = LifeAI.apply_continuation_margin(fit, full)
        @test LifeAI.apply_continuation_margin(fit, prompt, paths) == expected
        @test LifeAI.apply_continuation_margin(fit, (prompt, prompt), paths) == [expected, expected]
    end
end
end
