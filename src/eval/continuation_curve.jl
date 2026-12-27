function _continuation_coverage_grid(coverages)
    coverages isa Union{AbstractVector,Tuple} ||
        throw(ArgumentError("coverages must be a nonempty vector or tuple"))
    n = _sampling_length(coverages, "coverages")
    grid = [_continuation_set_coverage(coverages[begin + i]) for i in 0:(n - 1)]
    allunique(grid) || throw(ArgumentError("coverages must be distinct at Float64 precision"))
    return grid
end

# Curves only need the total hits and retained candidates at each threshold.
# Use the split sweep's intervals, but accumulate their endpoints directly
# instead of materializing events, per-question reports and size histograms.
struct _ContinuationCurveDeltas
    hits::Vector{Int}
    sizes::Vector{Int}
end

function _continuation_split_interval!(d::_ContinuationCurveDeltas, start, stop, size, _full, hit)
    start > stop && return
    d.hits[start] += hit
    d.hits[stop + 1] -= hit
    d.sizes[start] += size
    d.sizes[stop + 1] -= size
    return nothing
end

function _continuation_curve_workspace(inputs)
    m = length(inputs.calibration)
    # One sentinel after the final group closes intervals ending there.
    deltas = _ContinuationCurveDeltas(zeros(Int, m + 1), zeros(Int, m + 1))
    positions = sizehint!(Dict{Int,Int}(), m)
    total = sum(length, inputs.logprobs) * (m - 1)
    return (; fits=Vector{Tuple{Float64,Int}}(undef, m), positions, total, deltas,
            thresholds=Vector{Float64}(undef, m), observed=Vector{Float64}(undef, m))
end

# The same threshold can cover several adjacent ranks. Find the largest
# target that leaves every group's threshold unchanged, including ties.
function _continuation_curve_thresholds!(work, calibration, target)
    (; fits, positions, thresholds) = work
    through = 1.0
    for (i, (group, values)) in enumerate(calibration)
        m = length(values)
        rank = _continuation_set_rank(m, target)
        threshold = rank > m ? Inf : values[rank]
        fits[i] = (threshold, group)
        if isfinite(threshold)
            last_rank = searchsortedlast(values, threshold)
            through = min(through, last_rank / (m + 1))
        end
    end
    sort!(fits; alg=QuickSort)
    for (i, (threshold, group)) in enumerate(fits)
        thresholds[i] = threshold
        positions[group] = i
    end
    return through
end

function _continuation_curve_interval!(work, inputs, target)
    (; n, calibration, logprobs, labels, losses) = inputs
    (; fits, positions, thresholds, observed, deltas) = work
    through = _continuation_curve_thresholds!(work, calibration, target)
    fill!(deltas.hits, 0)
    fill!(deltas.sizes, 0)
    attempts = length(fits) - 1
    always_hit = never_hit = size_changed = always_keep_all = always_narrow_hit = always_empty = 0
    for i in 1:n
        group = labels[i]
        scores = logprobs[i]
        row = _continuation_split_row!(deltas, thresholds, positions[group], group, scores, losses[i])
        always_hit += row.hits == attempts
        never_hit += row.hits == 0
        size_changed += row.min_size != row.max_size
        always_keep_all += row.min_size == length(scores)
        always_narrow_hit += row.hits == attempts && row.max_size < length(scores)
        always_empty += row.max_size == 0
    end
    # Recover group totals by prefix sum. Exclude the calibration group
    # from each denominator, even when several groups share a threshold.
    hits = size = retained = 0
    min_mean_size, max_mean_size = Inf, 0.0
    for (i, (_, group)) in enumerate(fits)
        count = n - length(calibration[group])
        hits += deltas.hits[i]
        size += deltas.sizes[i]
        observed[i] = hits / count
        mean_size = size / count
        min_mean_size = min(min_mean_size, mean_size)
        max_mean_size = max(max_mean_size, mean_size)
        retained += size
    end
    sort!(observed; alg=QuickSort)
    evaluations = n * attempts
    stats = (; always_hit, never_hit, hit_changed=n - always_hit - never_hit, size_changed,
             always_keep_all, min_mean_size, max_mean_size, mean_size=retained / evaluations,
             mean_excluded=(work.total - retained) / evaluations, always_narrow_hit, always_empty)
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
    # The current interval borrows the sorted coverage vector. Each output
    # point owns only scalars, so the next interval can overwrite it.
    work = _continuation_curve_workspace(inputs)
    interval = _continuation_curve_interval!(work, inputs, grid[first(order)])
    point = _continuation_curve_point(interval, grid[first(order)])
    points = Vector{typeof(point)}(undef, length(grid))
    points[first(order)] = point
    for i in Iterators.drop(order, 1)
        target = grid[i]
        if target > interval.through
            interval = _continuation_curve_interval!(work, inputs, target)
        end
        points[i] = _continuation_curve_point(interval, target)
    end
    return (; count=inputs.n, group_count=length(inputs.calibration),
            temperature=t, inputs.ranking, points)
end
