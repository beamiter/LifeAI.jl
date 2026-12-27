# In this static grid two adjacent cells known to be open can be connected,
# even when only their neighbors have been visited. Unknown cells can bound
# an onward route but are never expanded or issued as the next move.
function _gridworld_known_prefixes(explorer)
    seen = Set([explorer.position])
    queue = [(explorer.position, 0, "")]
    head = 1
    optimistic = chosen = nothing
    while head <= length(queue)
        position, cost, first_move = queue[head]
        head += 1
        for direction in GRIDWORLD_DIRECTIONS
            cell = _gridworld_target(position, direction)
            (cell in seen || !_gridworld_possible_cell(explorer.known_size, cell)) && continue
            open = get(explorer.passable, cell, nothing)
            open === false && continue
            push!(seen, cell)
            move = cost == 0 ? direction : first_move
            if open === true && cell != explorer.goal
                push!(queue, (cell, cost + 1, move))
                continue
            end

            # Every feasible route either reaches the goal on known open
            # cells or has a first unknown cell. BFS finds the shortest
            # prefix to each. The remaining Manhattan distance is a lower
            # bound, even when hidden walls force a much longer detour.
            tail = abs(widen(cell[1]) - explorer.goal[1]) + abs(widen(cell[2]) - explorer.goal[2])
            projected_steps = cost + 1 + tail
            candidate = (; direction=move, via=open === true ? cell : position,
                          probe=open === true ? nothing : cell,
                          known_steps=cost + (open === true), projected_steps,
                          uncertainty=tail, score=projected_steps + tail)
            if isnothing(optimistic) || (projected_steps, tail) <
                    (optimistic.projected_steps, optimistic.uncertainty)
                optimistic = candidate
            end
            # Apply the hard action budget to distance, never to the score.
            projected_steps <= explorer.remaining || continue
            if isnothing(chosen) || (candidate.score, tail) < (chosen.score, chosen.uncertainty)
                chosen = candidate
            end
        end
    end
    return optimistic, chosen
end

"""
    plan_gridworld_lookahead(explorer)

Plan one legal move using only known cell occupancy in a static GridWorld.
Search known open cells up to the goal or the first unknown cell of each
possible route. For each candidate, `via` is the last known cell, `probe` the
first unknown cell (or `nothing` on an entirely known route), and
`known_steps` the distance to `via`. Estimate `projected_steps` by adding
one step into the probe and its Manhattan distance to the goal, if any.

`optimistic` minimizes projected steps. Its distance gives `lower_bound`.
Among candidates within the remaining budget, `chosen` minimizes projected
steps plus the Manhattan distance from the probe to the goal (`uncertainty`,
zero on known routes). Both rankings break ties by smaller uncertainty,
then BFS order. This heuristic may prefer a longer, better observed approach.
The score is neither an action count nor a guarantee of success.

Only `:ready` yields a nonempty `chosen` and an executable `action`. Replan
after each transition with [`update_gridworld_explorer!`](@ref).
"""
function plan_gridworld_lookahead(explorer::GridWorldExplorer)
    obs = explorer.observation
    optimistic, chosen = obs.terminal ? (nothing, nothing) : _gridworld_known_prefixes(explorer)
    status = if obs.success
        :succeeded
    elseif obs.terminal
        :exhausted
    elseif isnothing(optimistic)
        :unreachable
    elseif isnothing(chosen)
        :insufficient_budget
    else
        :ready
    end
    lower_bound = isnothing(optimistic) ? (obs.success ? 0 : nothing) : optimistic.projected_steps
    action = isnothing(chosen) ? nothing : AgentEnvironmentAction("move", chosen.direction)
    return (; status, action, lower_bound, optimistic, chosen, remaining_actions=explorer.remaining,
            visited_cells=length(explorer.visited), explorer.position, explorer.goal, obs.state_sha256)
end
