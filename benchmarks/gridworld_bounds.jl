# Hold both policies, their action limits and the observation budget fixed.
# Only the second planner is explicitly told the size of the playing field.
module GridWorldBoundsBenchmark
using LifeAI, JSON3
include("gridworld_tradeoff.jl")
const Previous = GridWorldTradeoffBenchmark

function compare(spec, retry_strategy)
    settings = (; strategy=:tradeoff, retry_strategy, scout_steps=18)
    a = run_gridworld_retries(spec; settings...)
    b = run_gridworld_retries(spec; settings..., known_size=(spec.width, spec.height))
    return a, b
end

function pair(walls; constant=false)
    spec = GridWorldSpec(; id="bounds", width=8, height=8, start=(1,1), goal=(8,8),
                         max_actions=18, walls)
    a, b = compare(spec, constant ? :tradeoff : :detour)
    # Cross-check the other retry strategy on the same map.
    if constant
        # The retry strategy cannot affect a successful first attempt.
        mixed = first(b.attempts).success || run_gridworld_retries(spec; strategy=:tradeoff,
            retry_strategy=:detour, scout_steps=18, known_size=(8,8)).success
        cross = (; switch_gain=!b.success && mixed, switch_loss=b.success && !mixed)
    else
        switch_lost = !a.success && run_gridworld_retries(spec; strategy=:tradeoff, scout_steps=18).success
        cross = (; switch_lost, recovered=switch_lost && b.success)
    end
    d = Previous.GridWorldExplorationBenchmark.distances(spec)
    feasible = get(d, spec.start, typemax(Int)) <= spec.max_actions
    for r in (a,b)
        @assert !r.success || feasible
        @assert !feasible || r.success || r.status === :attempt_limit
        @assert r.verified_outcomes == sum(t.verified_outcomes for t in r.attempts)
        @assert all(t -> t.verified_outcomes == length(t.transitions) <= spec.max_actions, r.attempts)
    end
    for t in b.attempts, f in t.frames
        f.method === :scout || continue
        @assert all(p -> all(x -> 1 <= x <= 8, p.cell), f.scout.probes)
    end
    old_tries, new_tries = length(a.attempts), length(b.attempts)
    before, after = a.verified_outcomes, b.verified_outcomes
    return (; feasible, first_old=first(a.attempts).success, first_new=first(b.attempts).success,
            old=a.success, new=b.success, gained=!a.success && b.success, lost=a.success && !b.success,
            old_tries, new_tries, saved=new_tries < old_tries, added=new_tries > old_tries,
            before, after, fewer=after < before, more=after > before, cross...)
end

function sweep(seed, count; constant=false)
    batches = Previous.layouts(seed, count)
    return map((0.10, 0.25, 0.40), Tuple(batches)) do rate, batch
        rows = [pair(walls; constant) for walls in batch]
        totals = NamedTuple{keys(first(rows))}(Tuple(sum(r[k] for r in rows) for k in keys(first(rows))))
        (; seed, rate, count, totals...)
    end
end

function main(args)
    all(arg -> arg in ("--held-out", "--constant"), args) && allunique(args) ||
        throw(ArgumentError("usage: julia --project=. benchmarks/gridworld_bounds.jl [--held-out] [--constant]"))
    for seed in ("--held-out" ∉ args ? (2290820, 2290821) : (2300818, 2300819))
        for row in sweep(seed, 1000; constant="--constant" in args)
            println(JSON3.write(row))
        end
        flush(stdout)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldBoundsBenchmark.main(ARGS)
end
