# Compare one cold attempt to up to three attempts with shared observations.
# A second cold attempt would follow the identical deterministic path.
module GridWorldRetryBenchmark
using LifeAI, JSON3
include("gridworld_exploration.jl")

function sweep(width, height, start, goal, budget; continuous=false)
    extra = [(x, y) for x in 1:width for y in 1:height if (x, y) ∉ (start, goal)]
    total = 2^length(extra)
    wins = zeros(Int, 3)
    successes = 0
    reachable = feasible = moves = retries = retry_moves = 0
    unreachable = insufficient_budget = attempt_limit = 0
    for mask in 0:(total - 1)
        walls = [p for (i, p) in enumerate(extra) if !iszero(mask & (1 << (i - 1)))]
        spec = GridWorldSpec(; id="retry", width, height, start, goal, walls,
                             max_actions=continuous ? 3 * budget : budget)
        if continuous
            uninterrupted = run_gridworld_navigation(spec)
            successes += uninterrupted.success
            moves += uninterrupted.verified_outcomes
            continue
        end
        run = run_gridworld_retries(spec)
        # Only the evaluation sees the complete map. In particular, there
        # is no feasibility prefilter before starting or retrying the task.
        distance = GridWorldExplorationBenchmark.distances(spec)
        possible = get(distance, start, typemax(Int)) <= budget
        reachable += haskey(distance, start)
        feasible += possible
        n = length(run.attempts)
        @assert 1 <= n <= 3
        @assert all(a -> a.verified_outcomes == length(a.path) - 1 <= budget, run.attempts)
        @assert sum(a -> a.verified_outcomes, run.attempts) == run.verified_outcomes
        @assert all(i -> run.attempts[i].prior_views > run.attempts[i-1].prior_views, 2:n)
        moves += run.verified_outcomes
        retries += n - 1
        retry_moves += run.verified_outcomes - first(run.attempts).verified_outcomes
        if run.success
            @assert possible && last(run.attempts).verified_outcomes >= distance[start]
            wins[n] += 1
        elseif run.status === :attempt_limit
            @assert n == 3 && run.restart_plan.status === :ready
            attempt_limit += 1
        elseif run.status === :unreachable
            @assert !haskey(distance, start)
            unreachable += 1
        else
            @assert run.status === :insufficient_budget && !possible
            insufficient_budget += 1
        end
    end
    continuous && return (; total, budget=3 * budget, successes, moves)
    return (; total, budget, feasible, reachable, first=wins[1], second=wins[2], third=wins[3],
            unreachable, insufficient_budget, attempt_limit, moves, retry_moves, retries)
end

function main(args)
    (isempty(args) || args == ["--continuous"]) ||
        throw(ArgumentError("usage: julia --project=. benchmarks/gridworld_retries.jl [--continuous]"))
    for cfg in ((5, 3, (1, 2), (5, 2), 6), (5, 3, (1, 2), (5, 2), 8),
                (5, 3, (1, 1), (5, 3), 6), (5, 3, (1, 1), (5, 3), 8),
                (4, 4, (1, 1), (4, 4), 6))
        println(JSON3.write(sweep(cfg...; continuous=!isempty(args))))
        flush(stdout)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldRetryBenchmark.main(ARGS)
end
