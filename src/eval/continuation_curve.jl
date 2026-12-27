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
# without per-question reports or size histograms.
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
    total = length(inputs.logprobs) * (m - 1)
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

# On dense grids, the two extreme thresholds *outside* a row's group
# suffice for every row statistic. Both can only grow as coverage rises,
# even when the identity of the group providing an extreme changes.
# A sortable UInt64 key holds (group ordinal, calibration rank, row)
# from most to least significant. Each fits in 20 bits under the current
# one-million-row limit. Group *labels* can still span the entire Int range.
const _CURVE_BITS = 20
const _CURVE_MASK = (UInt64(1) << _CURVE_BITS) - 1

mutable struct _ContinuationCurveGroup
    prefix::UInt64
    start::Int
    stop::Int
    lower::Int
    upper::Int
end

_continuation_curve_key(group, rank, row) =
    group.prefix | (UInt64(rank) << _CURVE_BITS) | UInt64(row)
_continuation_curve_row(key) = Int(key & _CURVE_MASK)

# Sorting every candidate is worthwhile only when many *different*
# cutoffs are requested. Use one calibration group's changing ranks as
# a lower bound, skipping small groups and grids consisting mostly of ties.
function _continuation_curve_use_index(inputs, grid, order)
    n = inputs.n
    n + 1 <= _CURVE_MASK || return false  # Includes the infinite-cutoff sentinel.
    minimum_changes = max(24, cld(2 * length(inputs.logprobs), n))
    length(grid) >= minimum_changes && n >= 4 * length(inputs.calibration) || return false
    ordered = view(grid, order)
    for scores in values(inputs.calibration)
        m = length(scores)
        m >= minimum_changes || continue
        i, changes = 1, 0
        while i <= length(ordered)
            rank = _continuation_set_rank(m, ordered[i])
            rank > m && break
            changes += 1
            changes >= minimum_changes && return true
            # A very fine grid can put many levels on the same cutoff.
            through = searchsortedlast(scores, scores[rank]) / (m + 1)
            i = searchsortedlast(ordered, through) + 1
        end
    end
    return false
end

function _continuation_curve_index!(inputs)
    (; n, calibration, labels, losses, logprobs, offsets) = inputs
    # Assign consecutive ordinals in this dictionary's unchanged traversal order.
    groups = Dict(g => _ContinuationCurveGroup(UInt64(i) << (2 * _CURVE_BITS), 0, 0, 0, 0)
                  for (i, g) in enumerate(keys(calibration)))
    # Row widths and target positions fit in Int32: reports are limited
    # to MAX_SAMPLING_VOCAB_SIZE (one million) candidates. The combined
    # number of candidates and every batch total still use native Int.
    rows = Vector{NTuple{3,Int32}}(undef, n)
    for i in 1:n
        scores = _continuation_split_scores(inputs, i)
        # All equal scores enter together, including both signs of zero.
        target = searchsortedlast(scores, -losses[i]; lt=(>))
        rows[i] = (0, 0, target)
    end
    # Every finite threshold is a calibration loss. Replace each score by
    # the first calibration rank that admits it. Rank n+1 handles scores
    # above every loss, admitted only at an infinite cutoff.
    sort!(losses; alg=QuickSort)
    # Each private Float64 is read once more before its slot is overwritten
    # with an integer event. Sorting groups the events and orders each group
    # by the first threshold admitting its candidates, with ties contiguous.
    events = reinterpret(UInt64, logprobs)
    for i in 1:n
        group = groups[labels[i]]
        for j in offsets[i]:(offsets[i + 1] - 1)
            rank = searchsortedfirst(losses, -logprobs[j]; lt=(<))
            events[j] = _continuation_curve_key(group, rank, i)
        end
        group.stop += offsets[i + 1] - offsets[i]
    end
    sort!(events; alg=QuickSort)
    # Turn group counts into contiguous inclusive ranges.
    cursor = 0
    for label in keys(calibration)
        group = groups[label]
        group.start = cursor + 1
        group.lower = group.upper = cursor
        cursor += group.stop
        group.stop = cursor
    end
    # Row labels are no longer needed. Reuse them for the population-wide
    # retained count at each finite rank, before excluding the calibration group.
    widths = fill!(labels, 0)
    for event in events
        rank = Int((event >> _CURVE_BITS) & _CURVE_MASK)
        rank <= n && (widths[rank] += 1)
    end
    cumsum!(widths, widths)
    return (; groups, rows, offsets, events, widths, totals=Ref((0, n, 0, 0, 0, n)))
end

# Advance the upper endpoint first. A row changes width exactly while
# the endpoints differ, and a narrow hit requires lo >= target and hi < full.
function _continuation_curve_advance!(index, group, low, high)
    always, never, changed, full_rows, narrow, empty_rows = index.totals[]
    events = index.events
    while group.upper < group.stop && events[group.upper + 1] <= high
        group.upper += 1
        i = _continuation_curve_row(events[group.upper])
        lo, hi, target = index.rows[i]
        full = index.offsets[i + 1] - index.offsets[i]
        changed += lo == hi
        empty_rows -= hi == 0
        hi += Int32(1)
        never -= hi == target
        narrow -= hi == full && lo >= target
        index.rows[i] = (lo, hi, target)
    end
    while group.lower < group.upper && events[group.lower + 1] <= low
        group.lower += 1
        i = _continuation_curve_row(events[group.lower])
        lo, hi, target = index.rows[i]
        full = index.offsets[i + 1] - index.offsets[i]
        lo += Int32(1)
        changed -= lo == hi
        always += lo == target
        full_rows += lo == full
        narrow += lo == target && hi < full
        index.rows[i] = (lo, hi, target)
    end
    index.totals[] = (always, never, changed, full_rows, narrow, empty_rows)
end

function _continuation_curve_counts!(index, work, inputs)
    (; fits, observed) = work
    # Dense and sparse sweeps are mutually exclusive. Borrow the spare
    # group-sized delta buffer for ranks, preserving equal thresholds.
    ranks = work.deltas.hits
    for (i, (threshold, _)) in enumerate(fits)
        ranks[i] = isinf(threshold) ? inputs.n + 1 : searchsortedlast(inputs.losses, threshold)
    end
    retained = 0
    min_mean_size, max_mean_size = Inf, 0.0
    for (i, (threshold, label)) in enumerate(fits)
        group = index.groups[label]
        low = ranks[i == 1 ? 2 : 1]
        high = ranks[i == length(fits) ? i - 1 : length(fits)]
        _continuation_curve_advance!(index, group, _continuation_curve_key(group, low, _CURVE_MASK),
                                     _continuation_curve_key(group, high, _CURVE_MASK))
        # The held-out population is the entire batch minus this group.
        own = inputs.calibration[label]
        count = inputs.n - length(own)
        rank = ranks[i]
        hits = min(rank, inputs.n) - searchsortedlast(own, threshold)
        own_events = view(index.events, group.start:group.stop)
        size = rank > inputs.n ? length(index.events) - length(own_events) :
               index.widths[rank] - searchsortedlast(own_events, _continuation_curve_key(group, rank, _CURVE_MASK))
        observed[i] = hits / count
        mean_size = size / count
        min_mean_size = min(min_mean_size, mean_size)
        max_mean_size = max(max_mean_size, mean_size)
        retained += size
    end
    return index.totals[], min_mean_size, max_mean_size, retained
end

function _continuation_curve_counts!(::Nothing, work, inputs)
    (; n, calibration, labels, losses) = inputs
    (; fits, positions, thresholds, observed, deltas) = work
    fill!(deltas.hits, 0)
    fill!(deltas.sizes, 0)
    attempts = length(fits) - 1
    always_hit = never_hit = size_changed = always_keep_all = always_narrow_hit = always_empty = 0
    for i in 1:n
        group = labels[i]
        scores = _continuation_split_scores(inputs, i)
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

    totals = (always_hit, never_hit, size_changed, always_keep_all, always_narrow_hit, always_empty)
    return totals, min_mean_size, max_mean_size, retained
end

function _continuation_curve_interval!(work, inputs, target, index)
    (; n, calibration) = inputs
    observed = work.observed
    through = _continuation_curve_thresholds!(work, calibration, target)
    totals, min_mean_size, max_mean_size, retained = _continuation_curve_counts!(index, work, inputs)
    always_hit, never_hit, size_changed, always_keep_all, always_narrow_hit, always_empty = totals
    attempts = length(calibration) - 1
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
are normalized once. Equal thresholds reuse the same evaluation. For dense
grids with many different thresholds, the sweep reuses the score buffer
and keeps additional counters per question and group.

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
    index = _continuation_curve_use_index(inputs, grid, order) ?
        _continuation_curve_index!(inputs) : nothing
    interval = _continuation_curve_interval!(work, inputs, grid[first(order)], index)
    point = _continuation_curve_point(interval, grid[first(order)])
    points = Vector{typeof(point)}(undef, length(grid))
    points[first(order)] = point
    for i in Iterators.drop(order, 1)
        target = grid[i]
        if target > interval.through
            interval = _continuation_curve_interval!(work, inputs, target, index)
        end
        points[i] = _continuation_curve_point(interval, target)
    end
    return (; count=inputs.n, group_count=length(inputs.calibration),
            temperature=t, inputs.ranking, points)
end
