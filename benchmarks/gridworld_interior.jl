# Each side starts from an empty observation history. Never pass dimensions
# to a planner. The full map is used for scoring only after both runs.
module GridWorldInteriorBenchmark
using LifeAI, JSON3, Random
include("gridworld_exploration.jl")

function layouts(seed, n, count)
    rng = Xoshiro(seed)
    return [[[(x,y) for y in 1:n for x in 1:n if (x,y) ∉ ((1,1), (8,8)) && rand(rng) < rate]
             for _ in 1:count] for rate in (0.10, 0.25, 0.40)]
end

function compare(spec, retry_strategy)
    settings = (; strategy=:tradeoff, retry_strategy, scout_steps=18)
    a = run_gridworld_retries(spec; settings...)
    b = run_gridworld_retries(spec; settings..., prefer_interior=true)
    return a, b
end

function score(spec, pair, distances)
    a, b = pair
    feasible = get(distances, spec.start, typemax(Int)) <= spec.max_actions
    for run in pair
        @assert !run.success || feasible
        @assert !feasible || run.success || run.status === :attempt_limit
        @assert run.verified_outcomes == sum(t.verified_outcomes for t in run.attempts)
        @assert all(t -> t.verified_outcomes == length(t.transitions) <= spec.max_actions, run.attempts)
    end
    for t in b.attempts, f in t.frames
        f.status === :ready && f.method !== :scout || continue
        r = f.interior
        @assert f.lower_bound <= min(f.remaining_actions, get(distances, f.position, typemax(Int)))
        @assert r.extent[1] <= spec.width && r.extent[2] <= spec.height
        if r.status === :ready
            @assert f.lower_bound <= r.lower_bound <= f.remaining_actions
        else
            @assert f.action.value == r.original_direction
        end
    end
    old_tries, new_tries = length(a.attempts), length(b.attempts)
    before, after = a.verified_outcomes, b.verified_outcomes
    changed = old_tries != new_tries || any(x.path != y.path for (x,y) in zip(a.attempts,b.attempts))
    return (; feasible, first_old=first(a.attempts).success, first_new=first(b.attempts).success,
            old=a.success, new=b.success, gained=!a.success && b.success, lost=a.success && !b.success,
            old_tries, new_tries, saved=new_tries < old_tries, added=new_tries > old_tries,
            before, after, fewer=after < before, more=after > before, changed)
end

function paired(walls, n)
    spec = GridWorldSpec(; id="interior", width=n, height=n, start=(1,1), goal=(8,8),
                         max_actions=18, walls)
    fixed = compare(spec, :tradeoff)
    # With no retry on either side the two experiments are identical.
    mixed = all(r -> first(r.attempts).success, fixed) ? fixed : compare(spec, :detour)
    d = GridWorldExplorationBenchmark.distances(spec)
    return (; tradeoff=score(spec, fixed, d), switch=score(spec, mixed, d))
end

function sweep(seed, n, count)
    result = NamedTuple[]
    for (rate, batch) in zip((0.10, 0.25, 0.40), layouts(seed, n, count))
        rows = [paired(walls, n) for walls in batch]
        for policy in (:tradeoff, :switch)
            fields = keys(first(rows)[policy])
            totals = NamedTuple{fields}(Tuple(sum(r[policy][k] for r in rows) for k in fields))
            push!(result, (; seed, rate, count, policy, totals...))
        end
    end
    return result
end

function main(args)
    isempty(args) || args == ["--extended"] ||
        throw(ArgumentError("usage: julia --project=. benchmarks/gridworld_interior.jl [--extended]"))
    seeds = isempty(args) ? (2290820, 2290821, 2300818, 2300819) : (2310818, 2310819)
    for seed in seeds
        for row in sweep(seed, isempty(args) ? 8 : 10, 1000)
            println(JSON3.write(row))
        end
        flush(stdout)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldInteriorBenchmark.main(ARGS)
end
