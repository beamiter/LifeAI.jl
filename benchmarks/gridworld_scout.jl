# Each member of a pair starts without prior views. The policy never sees
# the generator, the walls, or the post-run feasibility calculation.
module GridWorldScoutBenchmark
using LifeAI, JSON3
include("gridworld_tradeoff.jl")
const Previous = GridWorldTradeoffBenchmark

function pair(walls, strategy, allowance)
    spec = GridWorldSpec(; id="scout", width=8, height=8, start=(1,1), goal=(8,8),
                         max_actions=18, walls)
    # In the switch experiment, hold scouting fixed and vary only the
    # policy after the first attempt.
    if strategy === :switch
        a = run_gridworld_retries(spec; strategy=:tradeoff, scout_steps=allowance)
        b = run_gridworld_retries(spec; strategy=:tradeoff, retry_strategy=:detour,
                                  scout_steps=allowance)
    else
        a = run_gridworld_retries(spec; strategy)
        b = run_gridworld_retries(spec; strategy, scout_steps=allowance)
    end
    d = Previous.GridWorldExplorationBenchmark.distances(spec)
    feasible = get(d, spec.start, typemax(Int)) <= spec.max_actions
    @assert first(a.attempts).success == first(b.attempts).success
    for r in (a,b)
        @assert !r.success || feasible
        @assert !feasible || r.success || r.status === :attempt_limit
        @assert r.verified_outcomes == sum(t.verified_outcomes for t in r.attempts)
    end
    extra = 0
    for (i, t) in enumerate(b.attempts)
        @assert t.verified_outcomes == length(t.transitions) <= spec.max_actions
        used = 0
        for (j, f) in enumerate(t.frames)
            get(f, :method, nothing) === :scout || continue
            s = f.scout
            @assert i < 3 && !t.success && t.transitions[j].accepted
            @assert f.lower_bound > f.remaining_actions > s.distance > 0
            @assert s.distance <= s.allowance == allowance - used
            @assert s.restart_steps <= spec.max_actions
            @assert !isempty(s.probes) && all(p -> 2*s.distance < p.restart_distance, s.probes)
            used += 1
        end
        extra += used
    end
    old_tries, new_tries = length(a.attempts), length(b.attempts)
    before, after = a.verified_outcomes, b.verified_outcomes
    return (; feasible, first_try=first(a.attempts).success, old=a.success, new=b.success,
            gained=!a.success && b.success, lost=a.success && !b.success,
            old_tries, new_tries, saved=new_tries < old_tries, added=new_tries > old_tries,
            before, after, fewer=after < before, more=after > before, scouted=extra > 0, extra)
end

function sweep(seed, count, strategy; allowance=18)
    batches = Previous.layouts(seed, count)
    return map((0.10, 0.25, 0.40), Tuple(batches)) do rate, batch
        rows = [pair(walls, strategy, allowance) for walls in batch]
        totals = NamedTuple{keys(first(rows))}(Tuple(sum(r[k] for r in rows) for k in keys(first(rows))))
        (; seed, rate, count, strategy, allowance, totals...)
    end
end

function main(args)
    isempty(args) || args in (["--held-out"], ["--switch"]) ||
        throw(ArgumentError("usage: julia --project=. benchmarks/gridworld_scout.jl [--held-out | --switch]"))
    seeds = isempty(args) ? (2270818, 2280818, 2280819) : (2290818, 2290819)
    switching = args == ["--switch"]
    switching && (seeds = (2280818, 2280819, 2290820, 2290821))
    for seed in seeds
        for strategy in (switching ? (:switch,) : (:detour,:tradeoff))
            for row in sweep(seed, seed == 2270818 ? 500 : 1000, strategy)
                println(JSON3.write(row))
            end
            flush(stdout)
        end
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldScoutBenchmark.main(ARGS)
end
