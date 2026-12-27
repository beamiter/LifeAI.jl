# Run with julia --project=. benchmarks/continuation_sets.jl.
# To compare older versions, use the same file with --project=/path/to/checkout.
module ContinuationSetBenchmark

import LifeAI
using Statistics: median

function report(values)
    # The final candidate duplicates the second, including for target labels.
    results = [(; token_ids=[i], logprob=Float64(values[i])) for i in (1, 2, 3, 4, 2)]
    return (; ranking=:sum, results)
end

function measure(name, f, expected; rounds=9)
    function sample()
        run = @timed f()
        @assert isequal(run.value, expected)
        return (run.time, run.bytes)
    end
    sample()
    GC.gc()
    runs = [sample() for _ in 1:rounds]
    println((; name, rounds, median_ms=round(1000 * median(first.(runs)); digits=3),
             bytes=Int(median(last.(runs)))))
end

function main()
    # CPU scores after inference. At the calibrated threshold exactly one
    # third of predictions are empty, one third singletons and one third pairs.
    fit = LifeAI.fit_continuation_set(report((0, 0, -8, -8)), 5; coverage=0.5)
    cases = ((0, -4, -5, -6), (0, 0, -8, -8), (0, 0, 0, 0),
             (-6, 0, -4, -5), (-8, 0, 0, -8), (-1, -1, -1, -1))
    n = 15_000
    reports = [report(cases[mod1(i, length(cases))]) for i in 1:n]
    targets = Union{Int,Nothing}[i % 11 == 0 ? nothing : mod1(i, 5) for i in 1:n]
    predict() = LifeAI.continuation_prediction_set(fit, reports)
    evaluate() = LifeAI.evaluate_continuation_sets(fit, reports, targets)
    predictions = predict()
    held = evaluate()
    @assert held.empty_count == held.singleton_count == n ÷ 3 && held.mean_size == 1.0
    @assert [r.indices for r in predictions[1:6]] == [[1], [1, 2], Int[], [2], [2, 3], Int[]]
    @assert all(p.indices == r.indices && p.probabilities == r.probabilities
                for (p, r) in zip(predictions, held.results))
    println((; julia=VERSION, cpu=Sys.CPU_NAME, threads=Threads.nthreads(), questions=n,
             held.empty_count, held.singleton_count, held.hits, held.singleton_accuracy))
    measure(:predict, predict, predictions)
    measure(:evaluate, evaluate, held)
    if hasmethod(LifeAI.evaluate_continuation_sets, Tuple{typeof(fit), typeof(reports), typeof(targets)},
                 (:summary_only,))
        summary() = LifeAI.evaluate_continuation_sets(fit, reports, targets; summary_only=true)
        measure(:summary, summary, merge(held, (; results=nothing)))
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    ContinuationSetBenchmark.main()
end
