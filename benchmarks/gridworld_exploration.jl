# Enumerate all ordered starts, goals and wall subsets on a 3×3 grid.
# The oracle runs after exploration and never supplies a hint to the policy.
module GridWorldExplorationBenchmark
using LifeAI

function trial(spec)
    env = GridWorldEnvironment(spec)
    explorer = GridWorldExplorer(observe_agent_environment(env); spec_sha256=spec.sha256)
    checks = Tuple{NTuple{2,Int},Int}[]
    while true
        plan = plan_gridworld_exploration(explorer)
        plan.status === :ready || return (; plan.status, env.actions, checks)
        push!(checks, (plan.position, plan.lower_bound))
        transition = step_agent_environment!(env, plan.action)
        @assert transition.accepted
        update_gridworld_explorer!(explorer, transition)
    end
end

# Independent reverse BFS yields an exact remaining distance at every
# checkpoint, including after detours. Missing entries cannot reach the goal.
function distances(spec)
    queue = [spec.goal]
    distance = Dict(spec.goal => 0)
    head = 1
    while head <= length(queue)
        x, y = queue[head]
        head += 1
        for next in ((x - 1, y), (x + 1, y), (x, y - 1), (x, y + 1))
            1 <= next[1] <= spec.width && 1 <= next[2] <= spec.height || continue
            (next in spec.walls || haskey(distance, next)) && continue
            distance[next] = distance[(x, y)] + 1
            push!(queue, next)
        end
    end
    return distance
end

function sweep(; corners_only=false)
    cells = [(x, y) for x in 1:3 for y in 1:3]
    checked_actions = reachable = unreachable = optimal = within_two = steps = shortest = worst_extra = 0
    for start in cells, goal in cells
        start == goal && continue
        corners_only && (start != (1, 1) || goal != (3, 3)) && continue
        candidates = setdiff(cells, [start, goal])
        for mask in 0:127
            walls = [c for (i, c) in enumerate(candidates) if !iszero(mask & (1 << (i - 1)))]
            spec = GridWorldSpec(; id="sweep", width=3, height=3, start, goal, walls, max_actions=64)
            result = trial(spec)
            distance = distances(spec)
            for (position, bound) in result.checks
                @assert haskey(distance, position) == haskey(distance, start)
                if haskey(distance, position)
                    direct = abs(position[1] - goal[1]) + abs(position[2] - goal[2])
                    @assert direct <= bound <= distance[position]
                end
                checked_actions += 1
            end
            if !haskey(distance, start)
                @assert result.status === :unreachable
                unreachable += 1
            else
                @assert result.status === :succeeded
                extra = result.actions - distance[start]
                @assert extra >= 0
                reachable += 1
                optimal += iszero(extra)
                within_two += extra <= 2
                steps += result.actions
                shortest += distance[start]
                worst_extra = max(worst_extra, extra)
            end
        end
    end
    return (; total=reachable + unreachable, reachable, unreachable, optimal, within_two,
            steps, shortest, worst_extra, checked_actions)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(GridWorldExplorationBenchmark.sweep())
end
