function _continuation_coverage_grid(coverages)
    coverages isa Union{AbstractVector,Tuple} ||
        throw(ArgumentError("coverages must be a nonempty vector or tuple"))
    n = _sampling_length(coverages, "coverages")
    grid = [_continuation_set_coverage(coverages[begin + i]) for i in 0:(n - 1)]
    allunique(grid) || throw(ArgumentError("coverages must be distinct at Float64 precision"))
    return grid
end

# The same threshold can cover several adjacent ranks. Find the largest
# target that leaves every group's threshold unchanged, including ties.
function _continuation_curve_interval(inputs, target)
    (; n, calibration, logprobs) = inputs
    fits = map(collect(keys(calibration))) do group
        losses = calibration[group]
        m = length(losses)
        rank = _continuation_set_rank(m, target)
        threshold = rank > m ? Inf : losses[rank]
        (; group, calibration_count=m, rank, threshold)
    end
    through = minimum(fits) do f
        isinf(f.threshold) && return 1.0
        last_rank = searchsortedlast(calibration[f.group], f.threshold)
        return last_rank / (f.calibration_count + 1)
    end
    (; splits, results) = _continuation_split_sweep(inputs, fits)
    observed = sort!([s.coverage for s in splits])
    min_mean_size, max_mean_size = extrema(s -> s.mean_size, splits)
    attempts = length(splits) - 1
    always_hit = never_hit = size_changed = always_keep_all = always_narrow_hit = always_empty = 0
    for (row, scores) in zip(results, logprobs)
        always_hit += row.hits == attempts
        never_hit += row.hits == 0
        size_changed += row.min_size != row.max_size
        always_keep_all += row.min_size == length(scores)
        always_narrow_hit += row.hits == attempts && row.max_size < length(scores)
        always_empty += row.max_size == 0
    end
    # Each question is evaluated equally often, even with unequal groups.
    # Accumulate exact counts before dividing, including excluded options.
    retained = sum(splits) do s
        sum(size * count for (size, count) in s.size_counts)
    end
    total = sum(length, logprobs) * attempts
    evaluations = n * attempts
    stats = (; always_hit, never_hit, hit_changed=n - always_hit - never_hit, size_changed,
             always_keep_all, min_mean_size, max_mean_size, mean_size=retained / evaluations,
             mean_excluded=(total - retained) / evaluations, always_narrow_hit, always_empty)
    return (; through, observed, stats)
end

function _continuation_curve_point(interval, target)
    # Even if the predictions stay the same, a higher target can put more
    # groups below target. Equality counts as meeting the target.
    (; observed, stats) = interval
    below_target_groups = searchsortedfirst(observed, target) - 1
    return (; target, min_coverage=first(observed), max_coverage=last(observed),
            below_target_groups, stats...)
end

"""
    evaluate_continuation_curve(reports, targets, groups;
        coverages=(0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 0.99), temperature=1)

Compare coverage and set size across several targets with the same group
rotation as [`evaluate_continuation_splits`](@ref). Supply a nonempty
vector or tuple of distinct targets in (0, 1] at Float64 precision.
Each question is evaluated once per group other than its own. Reports
are normalized once. Equal thresholds reuse the same evaluation.

Return `count`, `group_count`, `temperature`, `ranking` and `points` in
the requested order. Each point gives the requested `target`, the range
of observed group coverages (`min_coverage`, `max_coverage`), the number
of groups strictly below target (`below_target_groups`), and the range
of group mean set sizes (`min_mean_size`, `max_mean_size`). `mean_size`
and `mean_excluded` average the numbers of distinct candidates retained
and excluded over all held-out evaluations.

Question counts summarize repeated evaluations. `always_hit`, `never_hit`
and `hit_changed` partition the questions by whether the answer was kept.
`size_changed` counts questions with varying set sizes. `always_keep_all`
and `always_empty` count questions that always retained all or none of the
choices. `always_narrow_hit` counts questions where every evaluation both
kept the answer and ruled out at least one choice.

The same questions contribute at multiple targets. Use an independent
test set to assess any operating point selected using this curve.
"""
function evaluate_continuation_curve(reports, targets, groups;
        coverages=(0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 0.99), temperature=1)
    grid = _continuation_coverage_grid(coverages)
    t = _continuation_temperature(temperature)
    inputs = _continuation_split_inputs(reports, targets, groups, t)
    foreach(sort!, values(inputs.calibration))
    order = sortperm(grid)
    interval = _continuation_curve_interval(inputs, grid[first(order)])
    point = _continuation_curve_point(interval, grid[first(order)])
    points = Vector{typeof(point)}(undef, length(grid))
    points[first(order)] = point
    for i in Iterators.drop(order, 1)
        target = grid[i]
        if target > interval.through
            interval = _continuation_curve_interval(inputs, target)
        end
        points[i] = _continuation_curve_point(interval, target)
    end
    return (; count=inputs.n, group_count=length(inputs.calibration),
            temperature=t, inputs.ranking, points)
end
