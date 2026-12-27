using Test
using LifeAI: evaluate_continuation_splits, fit_continuation_set, evaluate_continuation_sets

@testset "Calibrate on each group and evaluate only the other groups" begin
    row(id, p) = (; token_ids=[id], logprob=log(p))
    skew = (; ranking=:sum, results=[row(1, 1/4), row(2, 3/4), row(2, 3/4)])
    pair = (; ranking=:sum, results=[row(i, 1/2) for i in 1:2])
    triple = (; ranking=:sum, results=[row(i, 1/3) for i in 1:3])
    one = (; ranking=:sum, results=[row(1, 1/4), row(1, 1/4)])
    reports = [skew, pair, triple, one, skew, triple]
    targets = [1, 2, 2, 2, 3, 3]
    groups = [7, 0, 42, 7, 0, 7]
    inputs = deepcopy((reports, targets, groups))
    run = evaluate_continuation_splits(reports, targets, groups; coverage=3//5)
    @test run.count === 6 && run.coverage === 0.6
    @test run.temperature === 1.0 && run.ranking === :sum
    @test run.splits isa Vector && [s.group for s in run.splits] == [0, 7, 42]
    @test run.results isa Vector && [r.group for r in run.results] == groups
    @test [r.hits for r in run.results] == [1, 2, 1, 2, 2, 1]
    @test [r.min_size for r in run.results] == [1, 2, 0, 1, 2, 0]
    @test [r.max_size for r in run.results] == [2, 2, 3, 1, 2, 3]

    # Group 0 sets a 1/2 probability cutoff. Both uniform triples yield
    # empty sets. The duplicated single answer is both singleton and full.
    a, b, c = run.splits
    @test a.calibration_count == a.rank == 2 && a.threshold ≈ log(2)
    @test a.count == 4 && a.hits == 1 && a.coverage == 1/4
    @test a.mean_size == 0.5 && a.empty_count == 2 && a.full_count == 1
    @test a.singleton_count == 2 && a.singleton_hits == 1 && a.singleton_accuracy == 0.5
    @test [get(a.size_counts, k, 0) for k in 0:3] == [2, 2, 0, 0]

    # Group 7 includes the exact 1/4 boundary. The single calibration
    # question in group 42 forces an infinite threshold instead.
    @test b.calibration_count == b.rank == 3 && b.threshold ≈ log(4)
    @test b.count == b.hits == b.full_count == 3 && b.coverage == 1
    @test b.mean_size ≈ 7/3
    @test b.empty_count == b.singleton_count == b.singleton_hits == 0
    @test isnothing(b.singleton_accuracy)
    @test [get(b.size_counts, k, 0) for k in 0:3] == [0, 0, 2, 1]
    @test c.calibration_count == 1 && c.rank == 2 && c.threshold == Inf
    @test c.count == c.hits == c.full_count == 5 && c.mean_size == 2
    @test c.singleton_count == c.singleton_hits == 1 && c.singleton_accuracy == 1
    @test [get(c.size_counts, k, 0) for k in 0:3] == [0, 1, 3, 1]
    @test (reports, targets, groups) == inputs
    empty!(a.size_counts)
    @test get(b.size_counts, 2, 0) == 2
    repeated = evaluate_continuation_splits(Tuple(reports), Tuple(targets), Tuple(groups); coverage=0.6)
    @test get(first(repeated.splits).size_counts, 0, 0) == 2
    @test repeated.results == run.results
end

@testset "Offset inputs, sparse integer group labels and per-token temperature" begin
    rows = [(; token_ids=[id], mean_logprob=log(p)) for (id, p) in
            ((9, 1.0), (1, 1/16), (1, 1/16), (2, 1/4))]
    report = (; ranking=:mean, results=view(rows, Base.IdentityUnitRange(2:4)))
    reports = view(fill(report, 4), Base.IdentityUnitRange(2:4))
    targets = view([9, 9, 2, 3, 3], Base.IdentityUnitRange(3:5))
    large = typemax(Int)
    groups = view(Any[-1, -1, -1, big(large), UInt8(0), Int128(0)], Base.IdentityUnitRange(4:6))
    run = evaluate_continuation_splits(reports, targets, groups; coverage=0.5, temperature=2f0)
    @test run.temperature === 2.0 && run.ranking === :mean
    @test first(run.splits).group === 0 && last(run.splits).group === large
    @test first(run.splits).threshold ≈ -log(2/3)
    @test last(run.splits).threshold ≈ -log(1/3)
    @test [r.hits for r in run.results] == [0, 1, 1]
    @test run == evaluate_continuation_splits(fill(report, 3), (1, 3, 3), (large, 0, 0);
                                             coverage=0.5, temperature=2)
end

@testset "Reject invalid groupings, incomplete labels and incompatible rankings" begin
    row = (; token_ids=[1], logprob=-1.0, mean_logprob=-1.0)
    report = (; ranking=:sum, results=[row])
    pair = (report, report)
    run = evaluate_continuation_splits(pair, (1, 1), (0, 1))
    @test run.coverage === 0.9 && all(s -> s.threshold == Inf, run.splits)
    for (rs, ys, gs) in (([], [], []), (report, 1, 0), ((report,), [1], [0]),
                         (pair, [1], [0, 1]), (pair, [1, 1], [0]), (pair, [1, 1], (7, 7)),
                         (pair, [1, 1], 1), (pair, [1, 1], (7, big(7))))
        @test_throws ArgumentError evaluate_continuation_splits(rs, ys, gs)
    end
    for group in (-1, true, false, 1.0, 1//1, nothing, "1", big(typemax(Int)) + 1)
        @test_throws ArgumentError evaluate_continuation_splits(pair, (1, 1), (2, group))
    end
    for target in (nothing, missing, true, 0, 2, 1.0, big(typemax(Int)) + 1)
        @test_throws ArgumentError evaluate_continuation_splits(pair, (1, target), (0, 1))
    end
    for bad in (nothing, merge(report, (; ranking=:mean)), merge(report, (; indices=[1])),
                (; ranking=:sum, results=[row, merge(row, (; logprob=-2.0))]))
        @test_throws ArgumentError evaluate_continuation_splits((report, bad), (1, 1), (0, 1))
    end
    for bad in (true, 0, -1, NaN, Inf, nothing)
        @test_throws ArgumentError evaluate_continuation_splits(pair, (1, 1), (0, 1); coverage=bad)
        @test_throws ArgumentError evaluate_continuation_splits(pair, (1, 1), (0, 1); temperature=bad)
    end
    @test_throws ArgumentError evaluate_continuation_splits(pair, (1, 1), (0, 1); coverage=1.1)
end

@testset "Compact split reports preserve skipped sizes, ties and group exclusions" begin
    # A short first row forces the packed score buffer to grow. The long
    # rows have only two score levels, so large jumps in set size are normal.
    function question(k)
        rows = [(; token_ids=[i], logprob=i <= k ÷ 2 ? -1.0 : -8.0) for i in 1:k]
        return (; ranking=:sum, results=[rows; first(rows)])
    end
    widths = [1, 513, 3, 16, 513, 3, 16, 1, 2]
    reports = question.(widths)
    targets = [2, 514, 2, 3, 513, 2, 3, 1, 2]
    groups = [10, 10, 20, 20, 20, 30, 30, 40, 40]
    snapshot = deepcopy(reports)
    for coverage in (0.25, 0.5, 1.0)
        full = evaluate_continuation_splits(reports, targets, groups; coverage)
        compact = evaluate_continuation_splits(reports, targets, groups; coverage, summary_only=true)
        @test isequal(compact, merge(full, (; results=nothing)))
        for split in compact.splits
            train = groups .== split.group
            held = .!train
            fit = fit_continuation_set(reports[train], targets[train]; coverage)
            quality = evaluate_continuation_sets(fit, reports[held], targets[held])
            sizes = length.(getproperty.(quality.results, :indices))
            @test split.hits == quality.hits && split.mean_size == quality.mean_size
            @test split.full_count == count(sizes .== widths[held])
            @test split.size_counts == Dict(k => count(==(k), sizes) for k in unique(sizes))
            @test split.singleton_accuracy === quality.singleton_accuracy
        end
    end
    @test reports == snapshot
    @test_throws ArgumentError evaluate_continuation_splits(reports, [targets[1:end-1]; 0], groups;
                                                            summary_only=true)
end
