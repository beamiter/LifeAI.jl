# An option describes one point of the steps / unknown cells Pareto frontier.
# routes counts only routes through the recommended first exit for that point.
const _GridWorldOption = @NamedTuple{steps::Int, unknown::Int, direction::String, routes::Int}

function _gridworld_unknown_cost(strategy, value)
    if strategy !== :tradeoff
        isnothing(value) || throw(ArgumentError("unknown_cost requires strategy=:tradeoff"))
        return nothing
    end
    isnothing(value) && return 1
    cost = _strict_host_int(value, "unknown_cost")
    cost >= 0 || throw(ArgumentError("unknown_cost must be nonnegative"))
    return cost
end

# Look at the complete layer before extending it. All four neighbors of the
# current position have been observed. Never expand through the position
# itself, since a return to it would be dominated by dropping that cycle.
function _gridworld_layer_option(explorer, nodes, steps)
    best = nothing
    for direction in GRIDWORLD_DIRECTIONS
        cell = _gridworld_target(explorer.position, direction)
        get(explorer.passable, cell, false) || continue
        label = get(nodes, cell, nothing)
        isnothing(label) && continue
        label.steps + 1 == steps || continue
        if isnothing(best) || (label.unknown, -label.routes) < (best.unknown, -best.routes)
            best = (; steps, label.unknown, direction, label.routes)
        end
    end
    return best
end

# Reverse BFS by actual length. A later arrival at a cell matters only if
# it crosses fewer unknown cells than *every* shorter arrival. Grid neighbors
# have opposite parity, so writing the next layer cannot replace a label
# still to be read in this one. Equal labels share their suffix counts.
function _gridworld_tradeoffs(explorer, bounds, max_expansions)
    seed = (steps=0, unknown=0, routes=1)
    nodes = _gridworld_route_table(explorer, bounds, explorer.position, seed)
    return _gridworld_tradeoffs!(nodes, explorer, bounds, max_expansions)
end

function _gridworld_tradeoffs!(nodes, explorer, bounds, max_expansions)
    (; xmin, xmax, ymin, ymax) = bounds
    layer = [explorer.goal]
    following = _GridCell[]
    options = _GridWorldOption[]
    steps = 0
    while !isempty(layer)
        steps += 1
        option = _gridworld_layer_option(explorer, nodes, steps)
        if !isnothing(option)
            steps > explorer.remaining && return (; options, lower_bound=steps)
            if isempty(options) || option.unknown < last(options).unknown
                push!(options, option)
                option.unknown == 0 && break
            end
        end
        # If the budget is too small, keep going just far enough to
        # distinguish an optimistic distance from disconnection.
        steps >= explorer.remaining && !isempty(options) && break
        max_expansions -= length(layer)
        max_expansions < 0 && return nothing
        empty!(following)
        for cell in layer
            source = nodes[cell]
            for delta in _GRIDWORLD_OFFSETS
                next = cell .+ delta
                xmin <= next[1] <= xmax && ymin <= next[2] <= ymax || continue
                next == explorer.position && continue
                terrain = _gridworld_terrain(nodes, explorer, next)
                terrain < 0 && continue
                unknown = source.unknown + iszero(terrain)
                old = get(nodes, next, nothing)
                if isnothing(old) || unknown < old.unknown
                    (isnothing(old) || old.steps != steps) && push!(following, next)
                    nodes[next] = (; steps, unknown, source.routes)
                elseif old.steps == steps && old.unknown == unknown
                    routes = old.routes + min(typemax(Int) - old.routes, source.routes)
                    nodes[next] = (; steps, unknown, routes)
                end
            end
        end
        layer, following = following, layer
    end
    return (; options, lower_bound=isempty(options) ? nothing : first(options).steps)
end

"""
    plan_gridworld_tradeoff(explorer::GridWorldExplorer; unknown_cost=1, prefer_interior=false)

Compare optimistic routes within the remaining action budget. Each entry
of `options` spends strictly more steps to cross strictly fewer unknown
cells than its predecessor. For each pair, report the first direction
supporting the most matching routes and its count (capped at `typemax(Int)`).
Compare counts after saturation. Ties use north, east, south, west.
Unknown cells may turn out to be walls.

Minimize `steps + unknown_cost * unknown`, breaking ties by fewer unknowns.
The cost must be a nonnegative integer. Only physical steps count against
the budget. `lower_bound` is the optimistic distance, not the score.
Only a ready plan issues an action. Replan after each observation.

With `prefer_interior=true`, apply the same preference as
[`plan_gridworld_detour`](@ref) before optimizing the score. In that case
`options` and `chosen` describe the selected search. Its shortest route
may be longer than the full-map `lower_bound`. Each search has its own
expansion limit.

Over 65,536 cells or 262,144 label expansions, discard partial results and
use [`plan_gridworld_detour`](@ref) (which can itself use the frontier policy).
On fallback, `method` identifies the policy and `options` and `chosen` are
`nothing`.
"""
function plan_gridworld_tradeoff(explorer::GridWorldExplorer; unknown_cost=1,
                                 prefer_interior::Bool=false)
    cost = _gridworld_unknown_cost(:tradeoff, unknown_cost)
    return _gridworld_route_decision(explorer, nothing, :tradeoff, cost, prefer_interior)
end

function _gridworld_tradeoff_decision(explorer, prior, unknown_cost;
                                      max_expansions=262_144, bounds=_gridworld_detour_bounds(explorer))
    obs = explorer.observation
    options = _GridWorldOption[]
    lower_bound = obs.success ? 0 : nothing
    status = obs.success ? :succeeded : :exhausted
    chosen = action = nothing
    if !obs.terminal
        result = _gridworld_detour_fits(bounds) ?
            _gridworld_tradeoffs(explorer, bounds, max_expansions) : nothing
        if isnothing(result)
            plan = _gridworld_detour_decision(explorer, prior, bounds)
            return (; plan..., unknown_cost, options=nothing, chosen=nothing)
        end
        (; options, lower_bound) = result
        if isempty(options)
            status = isnothing(lower_bound) ? :unreachable : :insufficient_budget
        else
            status = :ready
            chosen = argmin(o -> (o.steps + widen(unknown_cost) * o.unknown, o.unknown), options)
            action = AgentEnvironmentAction("move", chosen.direction)
        end
    end
    return (; status, action, lower_bound, options, chosen, unknown_cost, method=:tradeoff,
            remaining_actions=explorer.remaining, visited_cells=length(explorer.visited),
            explorer.position, explorer.goal, obs.state_sha256)
end
