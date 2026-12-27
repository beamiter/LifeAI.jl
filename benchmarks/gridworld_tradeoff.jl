# Compare under equal budgets. The policy has no access to these maps.
module GridWorldTradeoffBenchmark
using LifeAI, JSON3, Random
include("gridworld_exploration.jl")

function layouts(seed, count)
    rng = Xoshiro(seed)
    return [[[(x,y) for y in 1:8 for x in 1:8 if (x,y) ∉ ((1,1), (8,8)) && rand(rng) < rate]
             for _ in 1:count] for rate in (0.10, 0.25, 0.40)]
end

function paired(walls; unknown_cost=1)
    spec = GridWorldSpec(; id="tradeoff", width=8, height=8, start=(1,1), goal=(8,8),
                         max_actions=18, walls)
    a = run_gridworld_retries(spec; strategy=:detour)
    b = run_gridworld_retries(spec; strategy=:tradeoff, unknown_cost)
    distances = GridWorldExplorationBenchmark.distances(spec)
    feasible = get(distances, spec.start, typemax(Int)) <= spec.max_actions
    for r in (a,b)
        @assert !r.success || feasible
        @assert !feasible || r.success || r.status === :attempt_limit
        @assert r.verified_outcomes == sum(t.verified_outcomes for t in r.attempts)
    end
    alternatives = longer = 0
    for run in b.attempts
        @assert run.verified_outcomes == length(run.transitions) <= spec.max_actions
        for f in run.frames
            @assert f.method === :tradeoff
            if f.status === :ready
                @assert f.lower_bound <= f.chosen.steps <= f.remaining_actions
                @assert f.lower_bound <= get(distances, f.position, typemax(Int))
                @assert f.action.value == f.chosen.direction
                alternatives += length(f.options) > 1
                longer += f.chosen.steps > f.lower_bound
            end
        end
    end
    old_first, new_first = first(a.attempts).success, first(b.attempts).success
    before, after = a.verified_outcomes, b.verified_outcomes
    return (; feasible, old_first, new_first, gained_first=!old_first && new_first,
            lost_first=old_first && !new_first, old=a.success, new=b.success,
            gained=!a.success && b.success, lost=a.success && !b.success,
            before, after, fewer=after < before, more=after > before,
            attempts_before=length(a.attempts), attempts_after=length(b.attempts),
            alternatives, longer)
end

function sweep(seed, count; io=stdout, unknown_cost=1)
    for (rate, batch) in zip((0.10, 0.25, 0.40), layouts(seed, count))
        rows = [paired(walls; unknown_cost) for walls in batch]
        totals = NamedTuple{keys(first(rows))}(Tuple(sum(r[k] for r in rows) for k in keys(first(rows))))
        println(io, JSON3.write((; seed, rate, count, unknown_cost, totals...)))
        flush(io)
    end
end

function main(args)
    isempty(args) || args == ["--held-out"] ||
        throw(ArgumentError("usage: julia --project=. benchmarks/gridworld_tradeoff.jl [--held-out]"))
    isempty(args) && return sweep(2270818, 500)
    for seed in (2280818, 2280819)
        sweep(seed, 1000)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldTradeoffBenchmark.main(ARGS)
end
