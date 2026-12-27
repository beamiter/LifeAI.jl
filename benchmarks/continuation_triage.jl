# Run with julia --project=. benchmarks/continuation_triage.jl. To compare
# revisions, run this same file with each checkout as the active project.
module ContinuationTriageBenchmark

import LifeAI
using Statistics: median
using Random: Xoshiro, shuffle!

function report(a, b, c, d)
    # Repeated paths resolve to their first index, including for labels.
    values = (a, b, c, d)
    return (; ranking=:sum, results=[(; token_ids=[i], logprob=Float64(values[i]))
                                   for i in (1, 2, 3, 4, 2)])
end

function measure(name, f; rounds=9)
    expected = f()
    function sample()
        run = @timed f()
        @assert run.value == expected
        return (run.time, run.bytes)
    end
    sample()
    GC.gc()
    runs = [sample() for _ in 1:rounds]
    println((; name, rounds, median_ms=round(1000 * median(first.(runs)); digits=3),
             bytes=Int(median(last.(runs)))))
end

function measure_summary(name, f, rule, reports, targets)
    hasmethod(f, Tuple{typeof(rule),typeof(reports),typeof(targets)}, (:summary_only,)) || return
    compact() = f(rule, reports, targets; summary_only=true)
    @assert isequal(compact(), merge(f(rule, reports, targets), (; results=nothing)))
    measure(name, compact)
end

function main()
    # Synthetic CPU scores isolate routing after inference. The measured
    # batches have equal numbers of answers, shortlists and full reviews.
    fit = LifeAI.fit_continuation_margin(report(0, -2, -8, -8), 1)
    audit = LifeAI.audit_continuation_margin(fit, fill(report(0, -3, -9, -9), 20), fill(1, 20))
    @assert audit.passed && fit.min_margin == 2.0
    policy = LifeAI.fit_continuation_triage(audit, report(0, -1, -7, -7), 5; coverage=0.5)
    cases = [(0, -3, -5, -6), (0, -0.5, -7, -7), (0, 0, 0, 0),
             (-5, -6, 0, -3), (0, 0, 0, -7), (0, -1.5, -7, -7)]
    n = 15_000
    reports = [report(cases[mod1(i, length(cases))]...) for i in 1:n]
    labels = [mod1(i, 5) for i in 1:n]
    targets = Union{Int,Nothing}[i % 11 == 0 ? nothing : labels[i] for i in 1:n]
    held = LifeAI.evaluate_continuation_triage(policy, reports, targets)
    veto = LifeAI.audit_continuation_shortlists(policy, reports, targets; max_miss=0.1)
    @assert held.answered == held.shortlisted == held.reviewed == n ÷ 3
    @assert !veto.passed && veto.shortlisted == held.shortlisted
    @assert veto.misses == held.shortlisted - held.shortlist_hits
    @assert [r.indices for r in held.results[1:6]] == [[1], [1, 2], Int[], [3], [1, 2, 3], Int[]]
    println((; julia=VERSION, cpu=Sys.CPU_NAME, threads=Threads.nthreads(), questions=n,
             held.answered, held.shortlisted, held.reviewed, veto.misses))
    measure(:fit_margin, () -> LifeAI.fit_continuation_margin(reports, targets).points)
    # Same batch size with n distinct positive margins in a fixed random order.
    margins = shuffle!(Xoshiro(213), collect(1:n))
    distinct = [report(0, -m, -n - 1, -n - 2) for m in margins]
    dense() = LifeAI.fit_continuation_margin(distinct, targets).points
    @assert [p.min_margin for p in dense()] == reverse(1:n)
    measure(:fit_distinct, dense)
    measure(:apply_margin, () -> LifeAI.apply_continuation_margin(audit, reports))
    measure(:evaluate_margin, () -> LifeAI.evaluate_continuation_margin(audit, reports, targets))
    measure(:audit_margin, () -> LifeAI.audit_continuation_margin(fit, reports, targets))
    measure(:fit_triage, () -> LifeAI.fit_continuation_triage(audit, reports, labels))
    measure(:apply_triage, () -> LifeAI.apply_continuation_triage(policy, reports))
    measure(:evaluate_triage, () -> LifeAI.evaluate_continuation_triage(policy, reports, targets))
    measure(:audit_shortlists, () -> LifeAI.audit_continuation_shortlists(policy, reports, targets))
    measure(:apply_veto, () -> LifeAI.apply_continuation_triage(veto, reports))
    measure_summary(:summary_margin, LifeAI.evaluate_continuation_margin, audit, reports, targets)
    measure_summary(:summary_triage, LifeAI.evaluate_continuation_triage, policy, reports, targets)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    ContinuationTriageBenchmark.main()
end
