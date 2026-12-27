# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter211ContinuationSplits
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

function check_splits(reports, targets, groups; coverage, temperature)
    actual = LifeAI.evaluate_continuation_splits(reports, targets, groups; coverage, temperature)
    n = length(reports)
    labels = sort(unique(groups))
    @test (actual.count, actual.coverage, actual.temperature, actual.ranking) ==
          (n, coverage, temperature, first(reports).ranking)
    @test [split.group for split in actual.splits] == labels

    # Replay each split independently with the Chapter 210 public APIs.
    # Collect every held-out prediction before computing per-question ranges.
    hits = zeros(Int, n)
    sizes = [Int[] for _ in 1:n]
    widths = [length(unique(row.token_ids for row in r.results)) for r in reports]
    for (group, split) in zip(labels, actual.splits)
        train = findall(==(group), groups)
        test = findall(!=(group), groups)
        fit = LifeAI.fit_continuation_set(reports[train], targets[train]; coverage, temperature)
        quality = LifeAI.evaluate_continuation_sets(fit, reports[test], targets[test])
        histogram = Dict{Int,Int}()
        full = singleton_hits = 0
        for (i, row) in zip(test, quality.results)
            k = length(row.indices)
            histogram[k] = get(histogram, k, 0) + 1
            full += k == widths[i]
            singleton_hits += k == 1 && row.hit
            push!(sizes[i], k)
            hits[i] += row.hit
        end
        @test (split.calibration_count, split.rank, split.threshold) ==
              (fit.count, fit.rank, fit.threshold)
        @test all(key -> getproperty(split, key) == getproperty(quality, key),
                  (:count, :hits, :coverage, :mean_size, :empty_count,
                   :singleton_count, :singleton_accuracy))
        @test (split.full_count, split.singleton_hits) == (full, singleton_hits)
        @test sum(values(split.size_counts)) == length(test) &&
              all(get(split.size_counts, k, 0) == get(histogram, k, 0) for k in 0:maximum(widths))
    end
    @test [(r.group, r.hits, r.min_size, r.max_size) for r in actual.results] ==
          [(groups[i], hits[i], minimum(sizes[i]), maximum(sizes[i])) for i in 1:n]
    return actual
end

function random_report(rng, ranking, scale)
    n = rand(rng, 1:12)
    totals = scale .* (rand(rng, Bool) ? randn(rng, n) : rand(rng, -2:2, n))
    order = shuffle!(rng, [1:n; rand(rng, 1:n, n)])
    # Use a duplicate occurrence as the target, including single-class rows.
    push!(order, rand(rng, order))
    rows = map(order) do i
        token_ids = fill(i, mod1(i, 4))
        logprob = totals[i]
        (; token_ids, logprob, mean_logprob=logprob / length(token_ids))
    end
    return (; ranking, results=rows)
end

@testset "Unequal calibration groups, sparse labels and input permutations" begin
    rng = Xoshiro(211)
    labels = [31, 0, 7, 100_003, 2]
    for ranking in (:sum, :mean), g in 2:5
        @testset "$ranking with $g groups" begin
            groups = Int[]
            for i in 1:g
                append!(groups, fill(labels[i], i <= 2 ? i : rand(rng, 4:12)))
            end
            scale = ldexp(1.0, rand(rng, -950:950))
            temperature = scale * exp2(4rand(rng) - 2)
            reports = [random_report(rng, ranking, scale) for _ in groups]
            targets = [length(r.results) for r in reports]
            coverage = (0.5, nextfloat(2 / 3), 0.9, 0.25)[g - 1]
            baseline = check_splits(reports, targets, groups; coverage, temperature)
            order = shuffle!(rng, collect(eachindex(groups)))
            permuted = LifeAI.evaluate_continuation_splits(
                reports[order], targets[order], groups[order]; coverage, temperature)
            @test permuted.splits == baseline.splits
            @test permuted.results == baseline.results[order]
        end
    end
end

function report_for(scores)
    return (; ranking=:sum, results=[(; token_ids=[i], logprob=x)
                                    for (i, x) in enumerate(scores)])
end

@testset "Tied, zero, finite extreme and infinite calibration thresholds" begin
    huge = floatmax(Float64)
    reports = report_for.([
        [0.0], [-huge, 0.0], [-huge, huge], [-huge, huge],
        [0.0, -1000.0], [0.0, -1000.0, -1001.0], [0.0; fill(-746.0, 100)],
        zeros(3), zeros(3),
    ])
    targets = [1, 1, 1, 1, 2, 2, 1, 2, 3]
    groups = [0, 9, 5, 5, 8, 8, 8, 3, 3]
    for temperature in (nextfloat(0.0), 1.0, huge)
        check_splits(reports, targets, groups; coverage=0.5, temperature)
    end
    # Every split includes all distinct choices, regardless of its size.
    all_choices = check_splits(reports, targets, groups; coverage=1.0, temperature=1.0)
    @test all(s -> s.full_count == s.hits == s.count, all_choices.splits)
    @test all(r -> r.hits == 4 && r.min_size == r.max_size, all_choices.results)
end

@testset "One calibration question per group with strictly increasing NLL" begin
    # Each threshold i includes answer 1 on exactly the i-1 earlier rows.
    # Answer 2 is always kept. Check the full table via its two margins.
    n = 16_384
    reports = [report_for([-1.0 - i / n, -1.0]) for i in 1:n]
    run = LifeAI.evaluate_continuation_splits(reports, fill(1, n), 1:n; coverage=0.5)
    @test length(run.splits) == length(run.results) == n
    @test all(i -> run.splits[i].hits == run.splits[i].full_count == i - 1, 1:n)
    @test all(i -> run.splits[i].singleton_count == n - i, 1:n)
    @test all(i -> run.results[i].hits == n - i, 1:n)
    @test all(i -> run.results[i].min_size == (i == 1 ? 2 : 1), 1:n)
    @test all(i -> run.results[i].max_size == (i == n ? 1 : 2), 1:n)
end
end
