# Synthetic CPU scores. Run with julia --project=. benchmarks/continuation_splits.jl
module ContinuationSplitBenchmark

using LifeAI: evaluate_continuation_splits, fit_continuation_set, evaluate_continuation_sets
using Random: Xoshiro
using Statistics: median

function separate(reports, targets, groups)
    # Reproduce every split with the single-calibration public APIs.
    hits = zeros(Int, length(groups))
    smallest = fill(typemax(Int), length(groups))
    largest = zeros(Int, length(groups))
    splits = map(sort(unique(groups))) do group
        train = findall(==(group), groups)
        test = findall(!=(group), groups)
        fit = fit_continuation_set(reports[train], targets[train])
        q = evaluate_continuation_sets(fit, reports[test], targets[test])
        sizes = Dict{Int,Int}()
        for (i, row) in zip(test, q.results)
            k = length(row.indices)
            sizes[k] = get(sizes, k, 0) + 1
            hits[i] += row.hit
            smallest[i] = min(smallest[i], k)
            largest[i] = max(largest[i], k)
        end
        (; group, fit.rank, fit.threshold, q.hits, q.mean_size, size_counts=sizes)
    end
    results = [(; group=groups[i], hits=hits[i], min_size=smallest[i], max_size=largest[i])
               for i in eachindex(groups)]
    return (; splits, results)
end

function sample(f, expected)
    measurement = @timed f()
    run = measurement.value
    @assert run.results == expected.results
    @assert length(run.splits) == length(expected.splits)
    for (actual, ref) in zip(run.splits, expected.splits)
        @assert all(k -> getproperty(actual, k) == getproperty(ref, k), keys(ref))
    end
    return (measurement.time, measurement.bytes)
end

function compare(reports, targets, groups, rounds)
    independent() = separate(reports, targets, groups)
    sweep() = evaluate_continuation_splits(reports, targets, groups)
    expected = independent()
    sample(independent, expected)
    sample(sweep, expected)
    GC.gc()
    pairs = map(1:rounds) do i
        isodd(i) && return (sample(independent, expected), sample(sweep, expected))
        combined = sample(sweep, expected)
        return (sample(independent, expected), combined)
    end
    stats(data) = (; median_ms=round(1000 * median(first.(data)); digits=3),
                   bytes=Int(median(last.(data))))
    summary = if hasmethod(evaluate_continuation_splits,
                           Tuple{typeof(reports),typeof(targets),typeof(groups)}, (:summary_only,))
        compact() = evaluate_continuation_splits(reports, targets, groups; summary_only=true)
        counts = merge(expected, (; results=nothing))
        sample(compact, counts)
        stats([sample(compact, counts) for _ in 1:rounds])
    end
    println((; groups=length(expected.splits), separate=stats(first.(pairs)),
             sweep=stats(last.(pairs)), summary))
end

function main()
    n, rounds = 2048, 9
    rng = Xoshiro(211)
    reports = map(1:n) do _
        scores = -6 .* rand(rng, 4)
        results = [(; token_ids=[i], logprob=scores[i]) for i in (1, 2, 3, 4, 2)]
        (; ranking=:sum, results)
    end
    targets = rand(rng, 1:5, n)
    println((; julia=VERSION, cpu=Sys.CPU_NAME, questions=n, rounds))
    for k in (4, 16, 64)
        compare(reports, targets, mod.(1:n, k), rounds)
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    ContinuationSplitBenchmark.main()
end
