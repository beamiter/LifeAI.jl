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
# sorted thresholds. Store just the changes at the ends of that interval.
struct _ContinuationSetChange
    size::Int
    full::Bool
    hit::Bool
    delta::Int8
end

function _continuation_split_interval!(changes, start, stop, size, full, hit)
    start > stop && return
    push!(changes[start], _ContinuationSetChange(size, full, hit, 1))
    if stop < length(changes)
        push!(changes[stop + 1], _ContinuationSetChange(size, full, hit, -1))
    end
end

function _continuation_split_row!(changes, thresholds, own, group, logprobs, loss)
    first_hit = searchsortedfirst(thresholds, loss)
    hits = 0
    min_size, max_size = length(logprobs), 0
    start = 1
    for size in 0:length(logprobs)
        full = size == length(logprobs)
        # Equal scores enter together. Use numeric order so -0.0 and 0.0 tie.
        stop = full ? length(thresholds) :
            searchsortedfirst(thresholds, -logprobs[size + 1]; lt=(<)) - 1
        if start <= stop
            # Remove exactly the split that used this question to calibrate.
            excluded = start <= own <= stop
            count = stop - start + 1 - excluded
            if count > 0
                hit = start >= first_hit
                hits += hit ? count : 0
                min_size = min(min_size, size)
                max_size = max(max_size, size)
                if excluded
                    _continuation_split_interval!(changes, start, own - 1, size, full, hit)
                    _continuation_split_interval!(changes, own + 1, stop, size, full, hit)
                else
                    _continuation_split_interval!(changes, start, stop, size, full, hit)
                end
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
        hits, total_size, full_count, singleton_hits = totals[]
        for event in changes[i]
            (; size, full, hit, delta) = event
            sizes[size] = get(sizes, size, 0) + delta
            iszero(sizes[size]) && delete!(sizes, size)
            total_size += size * delta
            full && (full_count += delta)
            hit && (hits += delta)
            hit && size == 1 && (singleton_hits += delta)
        end
        totals[] = (hits, total_size, full_count, singleton_hits)
        count = n - fits[i].calibration_count
        singleton_count = get(sizes, 1, 0)
        singleton_accuracy = iszero(singleton_count) ? nothing : singleton_hits / singleton_count
        (; fits[i]..., count, hits, coverage=hits / count, mean_size=total_size / count,
           empty_count=get(sizes, 0, 0), singleton_count, singleton_hits, singleton_accuracy,
           full_count, size_counts=copy(sizes))
    end
    return sort!(splits; by=s -> s.group)
end

function _continuation_split_inputs(reports, targets, groups, t)
    n = _continuation_evaluation_length(reports, targets)
    labels = _continuation_groups(groups, n)
    calibration = Dict{Int,Vector{Float64}}()
    logprobs = Vector{Vector{Float64}}(undef, n)
    losses = Vector{Float64}(undef, n)
    ranking = nothing
    buffers = _continuation_set_buffers()
    for i in 1:n
        report, target = reports[begin + (i - 1)], targets[begin + (i - 1)]
        d, loss = _continuation_set_example!(buffers, report, target, t, ranking)
        ranking = d.ranking
        # Keep an independent sorted row for all coverage levels.
        logprobs[i] = sort!(copy(d.logprobs); rev=true)
        losses[i] = loss
        push!(get!(Vector{Float64}, calibration, labels[i]), loss)
    end
    return (; n, calibration, labels, losses, logprobs, ranking)
end

function _continuation_split_sweep(inputs, fits)
    (; n, labels, losses, logprobs) = inputs
    sort!(fits; by=f -> (f.threshold, f.group))
    positions = Dict(f.group => i for (i, f) in enumerate(fits))
    thresholds = [f.threshold for f in fits]
    changes = [_ContinuationSetChange[] for _ in eachindex(fits)]
    results = map(1:n) do i
        group = labels[i]
        _continuation_split_row!(changes, thresholds, positions[group], group, logprobs[i], losses[i])
    end
    splits = _continuation_split_summaries(fits, changes, n)
    return (; splits, results)
end

"""
    evaluate_continuation_splits(reports, targets, groups; coverage=0.9, temperature=1)

Rotate the calibration group for split conformal prediction. Supply three
nonempty vectors or tuples of the same length. Each distinct nonnegative
integer group calibrates once using only its own rows. All other rows are
evaluated with that threshold. At least two groups are required. Every
report must satisfy [`fit_continuation_set`](@ref) with a present answer
and the same ranking. Fix temperature and group assignments in advance.

Return the question `count`, requested `coverage`, `temperature`, `ranking`,
and two vectors. Each entry of `splits` (ascending group label) gives its
`group`, `calibration_count`, `rank`, `threshold`, held-out `count`, `hits`,
observed `coverage`, `mean_size`, `empty_count`, `singleton_count`,
`singleton_hits`, `singleton_accuracy` and `full_count` (all distinct
candidates kept). The dictionary `size_counts` maps observed set sizes
to counts. Each row of `results` (input order) gives `group`, `hits`,
`min_size` and `max_size` across only the other groups' thresholds.

The held-out sets overlap when there are more than two groups. Use the
split results to assess sensitivity, not as independent observations or
as a coverage guarantee for a particular group.
"""
function evaluate_continuation_splits(reports, targets, groups; coverage=0.9, temperature=1)
    c = _continuation_set_coverage(coverage)
    t = _continuation_temperature(temperature)
    inputs = _continuation_split_inputs(reports, targets, groups, t)
    (; n, calibration, ranking) = inputs
    fits = map(collect(keys(calibration))) do group
        values = calibration[group]
        rank, threshold = _continuation_set_cutoff!(values, c)
        (; group, calibration_count=length(values), rank, threshold)
    end
    (; splits, results) = _continuation_split_sweep(inputs, fits)
    return (; count=n, coverage=c, temperature=t, ranking, splits, results)
end
