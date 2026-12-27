# Run with julia --project=. benchmarks/continuation_curve.jl
module ContinuationCurveBenchmark
using LifeAI: evaluate_continuation_curve
using Statistics: median
include(joinpath(@__DIR__, "..", "scripts", "compare_mmlu_splits.jl"))

function measure(f, expected)
    run = @timed f()
    @assert run.value == expected
    return (run.time, run.bytes)
end

function compare(reports, targets, groups, grid; rounds=9)
    # Each path produces the same 15 statistics for every target.
    separate() = [only(evaluate_continuation_curve(reports, targets, groups;
                        coverages=(c,)).points) for c in grid]
    combined() = evaluate_continuation_curve(reports, targets, groups; coverages=grid).points
    expected = separate()
    measure(separate, expected)
    measure(combined, expected)
    GC.gc()
    pairs = map(1:rounds) do i
        isodd(i) && return (measure(separate, expected), measure(combined, expected))
        batch = measure(combined, expected)
        return (measure(separate, expected), batch)
    end
    summarize(data) = (; median_ms=round(1000 * median(first.(data)); digits=3),
                       bytes=Int(median(last.(data))))
    println((; targets=length(grid), rounds, separate=summarize(first.(pairs)),
             combined=summarize(last.(pairs))))
end

function main()
    items = MMLUSplitComparison.Replay.frozen_items()
    reports, targets = MMLUSplitComparison.Replay.score_inputs(items)
    groups = MMLUSplitComparison.question_groups(items, 5)
    println((; julia=VERSION, cpu=Sys.CPU_NAME, questions=length(reports), groups=5))
    compare(reports, targets, groups, [0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 0.99])
    compare(reports, targets, groups, collect(1:100) ./ 100)
    compare(reports, targets, groups, collect(1:500) ./ 500)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    ContinuationCurveBenchmark.main()
end
