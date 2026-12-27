# Both policies run before the full-map distance check. Each starts with
# empty memory and gets at most three tries of the same length.
module GridWorldDetourBenchmark
using LifeAI, JSON3, Random
include("gridworld_exploration.jl")

function sweep(width, height, start, goal, budget)
    extra = [(x, y) for x in 1:width for y in 1:height if (x, y) ∉ (start, goal)]
    layouts = ([p for (i, p) in enumerate(extra) if !iszero(mask & (1 << (i - 1)))]
               for mask in 0:(2^length(extra) - 1))
    return compare_layouts(layouts, width, height, start, goal, budget)
end

function compare_layouts(layouts, width, height, start, goal, budget)
    total = length(layouts)
    feasible = old_first = new_first = old = new = 0
    gained_first = lost_first = gained = lost = 0
    before = after = fewer = more = attempts_before = attempts_after = 0
    for walls in layouts
        spec = GridWorldSpec(; id="detour", width, height, start, goal, walls, max_actions=budget)
        a = run_gridworld_retries(spec)
        b = run_gridworld_retries(spec; strategy=:detour)
        distances = GridWorldExplorationBenchmark.distances(spec)
        possible = get(distances, start, typemax(Int)) <= budget
        feasible += possible
        @assert !(a.success || b.success) || possible
        for run in b.attempts
            @assert run.verified_outcomes == length(run.transitions) <= budget
            for f in run.frames
                @assert f.method === :detour
                if haskey(distances, start)
                    @assert abs(f.position[1]-goal[1]) + abs(f.position[2]-goal[2]) <=
                            f.lower_bound <= distances[f.position]
                end
            end
        end
        @assert !possible || b.success || b.status === :attempt_limit
        win_a, win_b = first(a.attempts).success, first(b.attempts).success
        old_first += win_a
        new_first += win_b
        gained_first += win_b && !win_a
        lost_first += win_a && !win_b
        old += a.success
        new += b.success
        gained += b.success && !a.success
        lost += a.success && !b.success
        before += a.verified_outcomes
        after += b.verified_outcomes
        fewer += b.verified_outcomes < a.verified_outcomes
        more += b.verified_outcomes > a.verified_outcomes
        attempts_before += length(a.attempts)
        attempts_after += length(b.attempts)
    end
    return (; width, height, start, goal, budget, total, feasible, old_first, new_first,
            gained_first, lost_first, old, new, gained, lost, before, after, fewer, more,
            attempts_before, attempts_after)
end

function random_sweep()
    seed = 2270818
    rng = Xoshiro(seed)
    rates = (0.10, 0.25, 0.40)
    start, goal = (1, 1), (8, 8)
    function sample(rate)
        walls = Tuple{Int,Int}[]
        for y in 1:8, x in 1:8
            (x, y) in (start, goal) && continue
            rand(rng) < rate && push!(walls, (x, y))
        end
        return walls
    end
    # Generate all three batches before any policy runs.
    batches = [[sample(rate) for _ in 1:500] for rate in rates]
    for (rate, layouts) in zip(rates, batches)
        row = compare_layouts(layouts, 8, 8, start, goal, 18)
        println(JSON3.write((; seed, rate, row...)))
        flush(stdout)
    end
end

function main(args)
    args == ["--random"] && return random_sweep()
    isempty(args) || throw(ArgumentError("usage: julia --project=. benchmarks/gridworld_detour.jl [--random]"))
    for cfg in ((5, 3, (1, 2), (5, 2), 6), (5, 3, (1, 2), (5, 2), 8),
                (5, 3, (1, 1), (5, 3), 6), (5, 3, (1, 1), (5, 3), 8),
                (4, 4, (1, 1), (4, 4), 6))
        println(JSON3.write(sweep(cfg...)))
        flush(stdout)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldDetourBenchmark.main(ARGS)
end
