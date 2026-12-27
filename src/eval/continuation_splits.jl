function _continuation_groups(groups, n)
    groups isa Union{AbstractVector,Tuple} && _sampling_length(groups, "groups") == n ||
        throw(ArgumentError("each report must have one calibration group"))
    labels = Vector{Int}(undef, n)
    for i in 1:n
        g = groups[begin + (i - 1)]
        g isa Integer && !(g isa Bool) && 0 <= g <= typemax(Int) ||
            throw(ArgumentError("groups must be nonnegative integer labels that fit in Int"))
        labels[i] = Int(g)
    end
    all(==(first(labels)), labels) && throw(ArgumentError("at least two groups are required"))
    return labels
end

# A question contributes the same size and hit flag on a whole interval of
# sorted thresholds. Combine changes with the same endpoint and size as they
# arrive. No per-question event list survives the row.
struct _ContinuationSplitDeltas
    sizes::Vector{Dict{Int,Int}}
    totals::Vector{NTuple{4,Int}}
end

function _continuation_split_change!(changes, i, size, full, hit, delta)
    sizes = changes.sizes[i]
    sizes[size] = get(sizes, size, 0) + delta
    hits, retained, full_count, singleton_hits = changes.totals[i]
    changes.totals[i] = (hits + hit * delta, retained + size * delta, full_count + full * delta,
                         singleton_hits + (hit && size == 1) * delta)
    return nothing
end

function _continuation_split_interval!(changes::_ContinuationSplitDeltas, start, stop, size, full, hit)
    start > stop && return
    _continuation_split_change!(changes, start, size, full, hit, 1)
    if stop < length(changes.sizes)
        _continuation_split_change!(changes, stop + 1, size, full, hit, -1)
    end
end

function _continuation_split_row!(changes, thresholds, own, group, logprobs, loss)
    hits = 0
    min_size, max_size = length(logprobs), 0
    start = 1
    while start <= length(thresholds)
        # Jump to the last retained candidate, then to the last threshold
        # before the next one joins. This also skips ties and set sizes that
        # no group observes. Numeric comparisons keep signed zeros together.
        size = searchsortedlast(logprobs, -thresholds[start]; lt=(>))
        full = size == length(logprobs)
        stop = full ? length(thresholds) :
            searchsortedfirst(thresholds, -logprobs[size + 1]; lt=(<)) - 1
        # Remove exactly the split that used this question to calibrate.
        excluded = start <= own <= stop
        count = stop - start + 1 - excluded
        if count > 0
            hit = loss <= thresholds[start]
            hits += hit ? count : 0
            min_size = min(min_size, size)
            max_size = size
            if excluded
                _continuation_split_interval!(changes, start, own - 1, size, full, hit)
                _continuation_split_interval!(changes, own + 1, stop, size, full, hit)
            else
                _continuation_split_interval!(changes, start, stop, size, full, hit)
            end
        end
        start = stop + 1
    end
    return (; group, hits, min_size, max_size)
end

function _continuation_split_summaries(fits, changes, n)
    sizes = Dict{Int,Int}()
    # Keep the running totals concrete across iterations of the sweep.
    totals = Ref((0, 0, 0, 0))
    splits = map(eachindex(fits)) do i
        totals[] = totals[] .+ changes.totals[i]
        hits, total_size, full_count, singleton_hits = totals[]
        for (size, delta) in changes.sizes[i]
            sizes[size] = get(sizes, size, 0) + delta
            iszero(sizes[size]) && delete!(sizes, size)
        end
        (; group, calibration_count, rank, threshold) = fits[i]
        count = n - calibration_count
        singleton_count = get(sizes, 1, 0)
        singleton_accuracy = iszero(singleton_count) ? nothing : singleton_hits / singleton_count
        (; group, calibration_count, rank, threshold, count, hits,
           coverage=hits / count, mean_size=total_size / count,
           empty_count=get(sizes, 0, 0), singleton_count, singleton_hits, singleton_accuracy,
           full_count, size_counts=copy(sizes))
    end
    return sort!(splits; by=s -> s.group)
end

function _continuation_split_inputs(reports, targets, groups, t)
    n = _continuation_evaluation_length(reports, targets)
    labels = _continuation_groups(groups, n)
    calibration = Dict{Int,Vector{Float64}}()
    # Store sorted rows contiguously. Bound the capacity estimate when a
    # single long report precedes short multiple-choice rows. Reserve up
    # to 64 scores per question, reducing the cap on large batches to keep
    # the initial hint within 8 MiB or eight scores per question.
    logprobs = Float64[]
    offsets = Vector{Int}(undef, n + 1)
    offsets[1] = 1
    losses = Vector{Float64}(undef, n)
    ranking = nothing
    buffers = _continuation_set_buffers()
    for i in 1:n
        report, target = reports[begin + (i - 1)], targets[begin + (i - 1)]
        d, loss = _continuation_set_example!(buffers, report, target, t, ranking)
        ranking = d.ranking
        if i == 1
            hint = min(length(d.logprobs), 64, max(8, 1_048_576 ÷ n))
            sizehint!(logprobs, n * hint)
        end
        append!(logprobs, sort!(d.logprobs; rev=true))
        offsets[i + 1] = length(logprobs) + 1
        losses[i] = loss
        push!(get!(Vector{Float64}, calibration, labels[i]), loss)
    end
    return (; n, calibration, labels, losses, logprobs, offsets, ranking)
end

_continuation_split_scores(inputs, i) =
    view(inputs.logprobs, inputs.offsets[i]:(inputs.offsets[i + 1] - 1))

function _continuation_split_sweep(inputs, fits, summary_only)
    (; n, labels, losses) = inputs
    sort!(fits; by=f -> (f.threshold, f.group))
    positions = Dict(f.group => i for (i, f) in enumerate(fits))
    thresholds = [f.threshold for f in fits]
    changes = _ContinuationSplitDeltas([Dict{Int,Int}() for _ in eachindex(fits)],
                                        fill((0, 0, 0, 0), length(fits)))
    function visit(i)
        group = labels[i]
        scores = _continuation_split_scores(inputs, i)
        _continuation_split_row!(changes, thresholds, positions[group], group, scores, losses[i])
    end
    results = summary_only ? foreach(visit, 1:n) : map(visit, 1:n)
    splits = _continuation_split_summaries(fits, changes, n)
    return (; splits, results)
end

"""
    evaluate_continuation_splits(reports, targets, groups;
        coverage=0.9, temperature=1, summary_only=false)

Rotate the calibration group for split conformal prediction. Supply three
nonempty vectors or tuples of the same length. Each distinct nonnegative
integer group calibrates once using only its own rows. All other rows are
evaluated with that threshold. At least two groups are required. Every
report must satisfy [`fit_continuation_set`](@ref) with a present answer
and the same ranking. Fix temperature and group assignments in advance.

Return the question `count`, requested `coverage`, `temperature`, `ranking`,
`splits` and `results`. Each entry of `splits` (ascending group label) gives its
`group`, `calibration_count`, `rank`, `threshold`, held-out `count`, `hits`,
observed `coverage`, `mean_size`, `empty_count`, `singleton_count`,
`singleton_hits`, `singleton_accuracy` and `full_count` (all distinct
candidates kept). The dictionary `size_counts` maps observed set sizes
to counts. Each row of `results` (input order) gives `group`, `hits`,
`min_size` and `max_size` across only the other groups' thresholds.
Set `summary_only=true` to keep every split statistic while skipping the
per-question output vector and returning `results=nothing`.

The held-out sets overlap when there are more than two groups. Use the
split results to assess sensitivity, not as independent observations or
as a coverage guarantee for a particular group.
"""
function evaluate_continuation_splits(reports, targets, groups;
        coverage=0.9, temperature=1, summary_only::Bool=false)
    c = _continuation_set_coverage(coverage)
    t = _continuation_temperature(temperature)
    inputs = _continuation_split_inputs(reports, targets, groups, t)
    (; n, calibration, ranking) = inputs
    fits = map(collect(keys(calibration))) do group
        values = calibration[group]
        rank, threshold = _continuation_set_cutoff!(values, c)
        (; group, calibration_count=length(values), rank, threshold)
    end
    (; splits, results) = _continuation_split_sweep(inputs, fits, summary_only)
    return (; count=n, coverage=c, temperature=t, ranking, splits, results)
end
