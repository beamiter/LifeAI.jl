using Test
using LifeAI: evaluate_continuation_curve, evaluate_continuation_splits

@testset "Coverage targets in request order and shared thresholds" begin
    row(id, p) = (; token_ids=[id], logprob=log(p))
    sharp = (; ranking=:sum, results=[row(1, 0.9), row(2, 0.1)])
    skew = (; ranking=:sum, results=[row(1, 1/4), row(2, 3/4), row(2, 3/4)])
    pair = (; ranking=:sum, results=[row(i, 1/2) for i in 1:2])
    triple = (; ranking=:sum, results=[row(i, 1/3) for i in 1:3])
    reports = [sharp, skew, pair, triple]
    targets = [1, 3, 2, 1]
    groups = [9, 0, 42, 7]
    coverages = [0.75, 0.5, 0.25, 1.0]
    inputs = deepcopy((reports, targets, groups, coverages))
    curve = evaluate_continuation_curve(reports, targets, groups; coverages)
    @test keys(curve) == (:count, :group_count, :temperature, :ranking, :points)
    @test curve.count === 4 && curve.group_count === 4
    @test curve.temperature === 1.0 && curve.ranking === :sum
    @test curve.points isa Vector
    @test [p.target for p in curve.points] == coverages
    high, half, quarter, full = curve.points

    # With one calibration row per group, both low targets use the same
    # cutoffs. In input order the four groups get 0, 1, 2 and 3 hits out
    # of three, keeping 0, 1, 2 and 4 candidates respectively.
    @test quarter == (; target=0.25, min_coverage=0.0, max_coverage=1.0,
        below_target_groups=1, always_hit=1, never_hit=1, hit_changed=2,
        size_changed=2, always_keep_all=0, min_mean_size=0.0, max_mean_size=4/3,
        mean_size=7/12, mean_excluded=20/12, always_narrow_hit=1, always_empty=1)
    @test half == merge(quarter, (; target=0.5, below_target_groups=2))

    # At the infinite threshold the duplicate in the second report adds
    # no width. The four distinct candidate counts are 2, 2, 2 and 3.
    @test full == (; target=1.0, min_coverage=1.0, max_coverage=1.0,
        below_target_groups=0, always_hit=4, never_hit=0, hit_changed=0,
        size_changed=0, always_keep_all=4, min_mean_size=2.0, max_mean_size=7/3,
        mean_size=9/4, mean_excluded=0.0, always_narrow_hit=0, always_empty=0)
    @test high == merge(full, (; target=0.75))
    @test inputs == (reports, targets, groups, coverages)
    defaults = evaluate_continuation_curve(Tuple(reports), Tuple(targets), Tuple(groups))
    @test [p.target for p in defaults.points] == [0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 0.99]
    @test defaults.points[1:3] == [quarter, half, high]
end

@testset "Repeated hits with changing widths and nonempty misses" begin
    pair(p) = (; ranking=:sum, results=[(; token_ids=[1], logprob=log(p)),
                                       (; token_ids=[2], logprob=log1p(-p))])
    reports = (pair(0.9), pair(0.6), pair(0.99))
    curve = evaluate_continuation_curve(reports, (1, 1, 2), (0, 1, 2); coverages=(0.5,))
    # The first question always hits, once as a singleton and once as a
    # full pair. The last question always misses with a nonempty set.
    p = only(curve.points)
    @test p.always_hit == 1 && p.always_narrow_hit == p.always_keep_all == 0
    @test p.never_hit == 1 && p.always_empty == 0
    @test p.size_changed == 2 && p.hit_changed == 1
end

@testset "Offset inputs and unequal held-out counts on the curve" begin
    row(id, p) = (; token_ids=[id], mean_logprob=2 * log(p))
    skew = (; ranking=:mean, results=[row(1, 0.4), row(2, 0.6), row(2, 0.6)])
    sharp = (; ranking=:mean, results=[row(1, 0.9), row(2, 0.1)])
    triple = (; ranking=:mean, results=[row(i, 1/3) for i in 1:3])
    reports = view([sharp, skew, sharp, triple], Base.IdentityUnitRange(2:4))
    targets = view([9, 9, 3, 1, 1], Base.IdentityUnitRange(3:5))
    groups = view([-1, -1, -1, 0, 7, 7], Base.IdentityUnitRange(4:6))
    coverages = view([0//1, 1//2], Base.IdentityUnitRange(2:2))
    curve = evaluate_continuation_curve(reports, targets, groups; coverages, temperature=2f0)
    @test curve.count == 3 && curve.group_count == 2
    @test curve.temperature === 2.0 && curve.ranking === :mean
    # Group 0 keeps one candidate for sharp and none for triple. Group 7
    # keeps both distinct candidates for skew at temperature 2.
    p = only(curve.points)
    @test p.target === 0.5 && p.below_target_groups == 0
    @test p.min_coverage == 1/2 && p.max_coverage == 1
    @test p.min_mean_size == 1/2 && p.max_mean_size == 2
    @test p.mean_size == 1 && p.mean_excluded ≈ 4/3
    @test p.always_hit == 2 && p.never_hit == 1
    @test p.always_narrow_hit == p.always_keep_all == p.always_empty == 1
    @test p.hit_changed == p.size_changed == 0
    cold = evaluate_continuation_curve(reports, targets, groups; coverages=(0.5,))
    @test only(cold.points).always_narrow_hit == 2
end

@testset "Unequal folds swap threshold order and share cutoffs" begin
    # Group 19 has the smallest and then the largest finite cutoff. The
    # groups 2 and 31 tie at one rank despite different held-out counts.
    pair(p) = (; ranking=:sum, results=[(; token_ids=[1], logprob=log(p)),
                                       (; token_ids=[2], logprob=log1p(-p))])
    reports = pair.([0.9, 0.1, 0.8, 0.75, 0.65, 0.75, 0.85, 0.75, 0.5, 0.2])
    groups = [19, 19, 2, 2, 2, 31, fill(typemax(Int), 4)...]
    targets = fill(1, length(reports))
    coverages = [0.5, 1/3, 0.2, 1.0, nextfloat(1/3), nextfloat(0.5), 0.25, 2/3]
    curve = evaluate_continuation_curve(reports, targets, groups; coverages)
    for point in curve.points
        rot = evaluate_continuation_splits(reports, targets, groups; coverage=point.target)
        rates = [s.coverage for s in rot.splits]
        sizes = [s.mean_size for s in rot.splits]
        total = sum(sum(k * v for (k, v) in s.size_counts) for s in rot.splits)
        attempts = sum(s.count for s in rot.splits)
        @test (point.min_coverage, point.max_coverage) == extrema(rates)
        @test (point.min_mean_size, point.max_mean_size) == extrema(sizes)
        @test point.below_target_groups == count(<(point.target), rates)
        @test point.mean_size == total / attempts
        @test point.mean_excluded == (2 * attempts - total) / attempts
        @test point.size_changed == count(r -> r.min_size != r.max_size, rot.results)
    end
end

@testset "Reject invalid coverage grids and split inputs" begin
    row = (; token_ids=[1], logprob=-1.0, mean_logprob=-1.0)
    report = (; ranking=:sum, results=[row])
    reports, targets, groups = (report, report), (1, 1), (0, 1)
    for coverages in ((), [], 0.5, nothing, [0.5 1.0], (true,), (0,), (-0.5,),
                      (nextfloat(1.0),), (NaN,), (Inf,), ("0.5",), (nothing,),
                      [0.5, 0.5], (0.5, 1//2), (1, 1 - big"1e-30"))
        @test_throws ArgumentError evaluate_continuation_curve(reports, targets, groups; coverages)
    end
    for temperature in (true, 0, -1, Inf, NaN, nothing)
        @test_throws ArgumentError evaluate_continuation_curve(reports, targets, groups; temperature)
    end
    for (rs, ys, gs) in (([], [], []), (report, 1, 0), (reports, [1], groups),
                         (reports, targets, [0]), (reports, targets, (1, 1)),
                         (reports, targets, (0, true)), (reports, targets, (-1, 2)),
                         (reports, (1, nothing), groups), (reports, (1, 2), groups))
        @test_throws ArgumentError evaluate_continuation_curve(rs, ys, gs)
    end
    for bad in (merge(report, (; ranking=:mean)), merge(report, (; indices=[1])))
        @test_throws ArgumentError evaluate_continuation_curve((report, bad), targets, groups)
    end
end

@testset "Dense coverage grids agree exactly with independent single-level sweeps" begin
    # Uneven folds change threshold order. Include tied scores, repeated token
    # paths, a singleton and an effectively zero-probability target.
    function report(i)
        scores = i == 1 ? (0.0,) :
                 i == 2 ? (floatmax(Float64), -floatmax(Float64)) :
                 (0.0, -i / 47, -i / 47, -i / 29)
        ids = [eachindex(scores)..., lastindex(scores)]
        return (; ranking=:sum,
            results=[(; token_ids=[j], logprob=scores[j]) for j in ids])
    end
    reports = report.(1:180)
    targets = [i % 4 == 0 ? 1 : length(r.results) for (i, r) in enumerate(reports)]
    grid = [1.0, nextfloat(0.5), reverse(collect(1:99) ./ 100)...]
    for groups in (repeat([0, typemax(Int)], 90), [fill(2, 17); fill(5, 80); fill(0, 83)])
        before = deepcopy((reports, targets, groups, grid))
        curve = evaluate_continuation_curve(reports, targets, groups; coverages=grid)
        @test length(curve.points) == length(grid)
        for (target, point) in zip(grid, curve.points)
            single = evaluate_continuation_curve(reports, targets, groups; coverages=(target,))
            @test isequal(point, only(single.points))
        end
        @test (reports, targets, groups, grid) == before
    end
end
