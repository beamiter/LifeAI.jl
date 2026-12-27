# Standalone CPU check. Run with julia --project=. and this file's path.
module Chapter212ContinuationCurve
using Test
using Random: Xoshiro, randn, shuffle!
import LifeAI

# Evaluate each target and group independently. Keep every held-out result
# so the oracle can count outcomes directly, without a threshold sweep.
function reference_point(reports, targets, groups, widths, target, temperature)
    rates, sizes = Float64[], Float64[]
    hits = [Bool[] for _ in reports]
    counts = [Int[] for _ in reports]
    for group in unique(groups)
        train = findall(==(group), groups)
        test = findall(!=(group), groups)
        fit = LifeAI.fit_continuation_set(reports[train], targets[train];
                                          coverage=target, temperature)
        quality = LifeAI.evaluate_continuation_sets(fit, reports[test], targets[test])
        push!(rates, quality.coverage)
        push!(sizes, quality.mean_size)
        for (i, row) in zip(test, quality.results)
            push!(hits[i], row.hit)
            push!(counts[i], length(row.indices))
        end
    end

    # Each question appears G-1 times, even for groups of unequal sizes.
    attempts = sum(length, counts)
    excluded = sum(widths[i] - k for i in eachindex(counts) for k in counts[i])
    return (; target, min_coverage=minimum(rates), max_coverage=maximum(rates),
            below_target_groups=count(<(target), rates),
            always_hit=count(all, hits), never_hit=count(h -> !any(h), hits),
            hit_changed=count(h -> !allequal(h), hits),
            size_changed=count(s -> !allequal(s), counts),
            always_keep_all=count(i -> all(==(widths[i]), counts[i]), eachindex(counts)),
            min_mean_size=minimum(sizes), max_mean_size=maximum(sizes),
            mean_size=sum(sum, counts) / attempts, mean_excluded=excluded / attempts,
            always_narrow_hit=count(i -> all(hits[i]) && all(<(widths[i]), counts[i]),
                                    eachindex(counts)),
            always_empty=count(s -> all(iszero, s), counts))
end

function check_curve(reports, targets, groups, coverages, temperature)
    result = LifeAI.evaluate_continuation_curve(reports, targets, groups; coverages, temperature)
    @test (result.count, result.group_count, result.temperature, result.ranking) ==
          (length(reports), length(unique(groups)), temperature, first(reports).ranking)
    @test [p.target for p in result.points] == collect(coverages)
    widths = [length(unique(row.token_ids for row in r.results)) for r in reports]
    for point in result.points
        ref = reference_point(reports, targets, groups, widths, point.target, temperature)
        @test all(keys(ref)) do key
            x, y = getproperty(point, key), getproperty(ref, key)
            y isa Int ? x == y : isapprox(x, y; rtol=1e-12, atol=1e-14)
        end
    end

    # Increasing the target can only add candidates within each fixed split.
    # The number of groups below target need not be monotonic.
    ordered = sort(result.points; by=p -> p.target)
    @test all(key -> issorted(getproperty.(ordered, key)),
              (:min_coverage, :max_coverage, :min_mean_size, :max_mean_size,
               :mean_size, :always_hit, :always_keep_all))
    @test all(key -> issorted(getproperty.(ordered, key); rev=true),
              (:mean_excluded, :never_hit, :always_empty))
    return result.points
end

function random_report(rng, ranking, scale)
    n = rand(rng, 1:10)
    totals = scale .* (rand(rng, Bool) ? randn(rng, n) : rand(rng, -2:2, n))
    order = shuffle!(rng, [1:n; rand(rng, 1:n, n)])
    push!(order, rand(rng, order))
    rows = map(order) do i
        token_ids = fill(i, mod1(i, 4))
        logprob = totals[i]
        (; token_ids, logprob, mean_logprob=logprob / length(token_ids))
    end
    return (; ranking, results=rows)
end

@testset "Rotating uneven groups with duplicate targets, ties and shuffled coverages" begin
    rng = Xoshiro(212)
    labels = [31, 0, 5, 100_003, 7]
    for ranking in (:sum, :mean), g in 2:5
        @testset "$ranking with $g groups" begin
            groups = Int[]
            for i in 1:g
                append!(groups, fill(labels[i], i <= 2 ? i : rand(rng, 4:12)))
            end
            shuffle!(rng, groups)
            scale = ldexp(1.0, rand(rng, -950:950))
            reports = [random_report(rng, ranking, scale) for _ in groups]
            targets = [length(r.results) for r in reports]
            grid = shuffle!(rng, [0.1, 0.25, 0.5, nextfloat(0.5), nextfloat(2/3), 0.9, 1.0])
            check_curve(reports, targets, groups, grid, scale * exp2(4rand(rng) - 2))
        end
    end
end

@testset "Identical thresholds can fall on opposite sides of the requested coverage" begin
    rows = [(; token_ids=[i], logprob=-Float64(i)) for i in (1, 2, 1)]
    reports = fill((; ranking=:sum, results=rows), 6)
    # Group 0 keeps only class 1 and hits one third of group 9. Group 9
    # keeps both classes at either target, and therefore hits all of group 0.
    points = check_curve(reports, [1, 3, 1, 3, 2, 2], [0, 0, 0, 9, 9, 9],
                         (0.4, 0.3, 1.0, 0.25), 1.0)
    a, b = points[1:2]
    @test a.mean_size == b.mean_size == 1.5
    @test a.always_narrow_hit == b.always_narrow_hit == 1
    @test a.below_target_groups == 1 && b.below_target_groups == 0
end

report_for(scores) = (; ranking=:sum, results=[(; token_ids=[i], logprob=x)
                                              for (i, x) in enumerate(scores)])

@testset "Empty sets, underflowed mass and infinite cutoffs" begin
    reports = report_for.([[0.0], [0.0; fill(-746.0, 100)], zeros(4)])
    narrow, wide = check_curve(reports, [1, 1, 1], [3, 1, 9], (0.5, nextfloat(0.5)), 1.0)
    @test narrow.always_empty == 1 && narrow.always_keep_all == 1
    @test wide.always_empty == 0 && wide.always_keep_all == 3

    huge = floatmax(Float64)
    reports = report_for.([[-huge, huge], [-huge / 2, huge], [0.0, -1000.0],
                           [0.0, -999.0, -1001.0], zeros(2), [0.0]])
    for t in (nextfloat(0.0), 1.5, huge)
        check_curve(reports, [1, 1, 2, 3, 1, 1], [0, 8, 5, 5, 8, 5],
                    (0.9, 0.5, 0.25, 0.75), t)
    end
end

@testset "Dense grid of targets spanning only two threshold configurations" begin
    n = 8192
    reports = fill(report_for([0.0, -1.0]), n)
    groups = repeat(1:(n ÷ 2), 2)
    grid = [collect(16384:-1:1) ./ 16384; prevfloat(2/3); 2/3; nextfloat(2/3)]
    # Two equal calibration scores per group. The two finite ranks yield
    # identical sets. Only rank 3 admits the lower-scoring second class.
    run = LifeAI.evaluate_continuation_curve(reports, fill(1, n), groups; coverages=grid)
    @test [p.target for p in run.points] == grid
    @test all(p -> p.always_hit == n && p.below_target_groups == 0, run.points)
    @test all(p -> p.mean_size == (p.target <= 2/3 ? 1.0 : 2.0), run.points)
    @test all(p -> p.always_narrow_hit == (p.target <= 2/3 ? n : 0), run.points)
    @test all(p -> p.always_keep_all == n - p.always_narrow_hit, run.points)
end

@testset "Distinct thresholds reuse group-sized scratch across the grid" begin
    # Each group contains the same 256 questions with increasing loss for
    # class 2. All 128 targets induce different joint cutoffs. Class 1 is
    # always retained, and class 2 is retained on exactly rank/256 rows.
    m, g = 256, 8
    reports = [report_for([0.0, -j / 100]) for j in 1:m for _ in 1:g]
    targets = fill(2, length(reports))
    groups = repeat(1:g, m)
    single, grid = [0.5], collect(1:128) ./ 128
    run(cs) = LifeAI.evaluate_continuation_curve(reports, targets, groups; coverages=cs)
    run(single)
    curve = run(grid)
    @test all(curve.points) do point
        hit_rate = min(m, ceil(Int, (m + 1) * point.target)) / m
        point.min_coverage == point.max_coverage == hit_rate &&
            point.mean_size == 1 + hit_rate && point.mean_excluded == 1 - hit_rate
    end
    # Allow the output points, grid validation and sorting. Even a single
    # extra question-sized vector per cutoff exceeds this allowance.
    one = @allocated run(single)
    many = @allocated run(grid)
    @info "Allocated bytes for curve sweeps" one many
    @test many <= one + 1024 * length(grid)
end

@testset "Dense ranks keep ties together and reserve the infinite cutoff" begin
    # Every group sees the same rows. Two candidates enter together at
    # each finite rank. The last three scores lie beyond all target losses.
    labels = [typemax(Int), 0, typemax(Int) - 1, 1]
    m, g = 256, length(labels)
    reports = [report_for([0.0, -j / 100, -j / 100, -100.0, -300.0, -500.0])
               for j in 1:m for _ in labels]
    targets = fill(3, length(reports))
    groups = repeat(labels, m)
    single = [0.5]
    last_finite = m / (m + 1)
    grid = [nextfloat(last_finite), last_finite, (collect(64:-1:1) ./ 64)...]
    run(cs) = LifeAI.evaluate_continuation_curve(reports, targets, groups; coverages=cs)
    run(single)
    curve = run(grid)
    @test curve.points[1].always_keep_all == m * g
    @test curve.points[2].always_narrow_hit == m * g
    @test curve.points[2].mean_size == 3.0
    for (j, p) in zip(64:-1:1, curve.points[3:end])
        rank = cld((m + 1) * j, 64)
        @test p.always_hit == g * min(rank, m)
        @test p.mean_size == (rank > m ? 6.0 : 1 + 2 * rank / m)
        @test p.size_changed == p.hit_changed == 0
    end
    # Enough room for grid output and per-row counters, but not another
    # (Float64, Int) event vector covering every distinct candidate.
    one = @allocated run(single)
    many = @allocated run(grid)
    @test many <= one + 1024 * length(grid)
end
end
