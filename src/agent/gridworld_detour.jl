# Without public dimensions, the positive quadrant has no upper boundary.
# Surround the observed cells and the goal with one extra lane of unknown
# cells. Any route leaving this rectangle can be shortened by projecting
# the excursion onto that lane, which contains no known walls. This
# preserves all shortest routes.
function _gridworld_detour_bounds(explorer)
    xmin, ymin = explorer.goal
    xmax, ymax = explorer.goal
    for (x, y) in keys(explorer.passable)
        x > 0 && y > 0 || continue
        xmin, xmax = min(xmin, x), max(xmax, x)
        ymin, ymax = min(ymin, y), max(ymax, y)
    end
    xmin, ymin = max(1, xmin - 1), max(1, ymin - 1)
    xmax += xmax < typemax(Int)
    ymax += ymax < typemax(Int)
    if !isnothing(explorer.known_size)
        # Beyond a public edge there is no legal excursion to project.
        xmax = min(xmax, explorer.known_size[1])
        ymax = min(ymax, explorer.known_size[2])
    end
    return (; xmin, xmax, ymin, ymax)
end

function _gridworld_detour_fits(bounds)
    (; xmin, xmax, ymin, ymax) = bounds
    return widen(xmax - xmin + 1) * (ymax - ymin + 1) <= 65_536
end

# Count shortest suffixes without enumerating paths. A full BFS layer is
# finalized before any successor uses its count or minimum unknown count.
function _gridworld_detour_distances(explorer, bounds, stop=explorer.position)
    nodes = _gridworld_route_table(explorer, bounds, stop, (distance=0, routes=1, unknown=0))
    return _gridworld_detour_distances!(nodes, explorer, bounds, stop)
end

function _gridworld_detour_distances!(nodes, explorer, bounds, stop)
    (; xmin, xmax, ymin, ymax) = bounds
    layer, following = [explorer.goal], _GridCell[]
    distance = 0
    while !isempty(layer) && isnothing(get(nodes, stop, nothing))
        distance += 1
        empty!(following)
        for cell in layer
            source = nodes[cell]
            for delta in _GRIDWORLD_OFFSETS
                next = cell .+ delta
                xmin <= next[1] <= xmax && ymin <= next[2] <= ymax || continue
                terrain = _gridworld_terrain(nodes, explorer, next)
                terrain < 0 && continue
                old = get(nodes, next, nothing)
                unknown = source.unknown + iszero(terrain)
                if isnothing(old)
                    nodes[next] = (; distance, source.routes, unknown)
                    push!(following, next)
                elseif old.distance == distance
                    routes = old.routes + min(typemax(Int) - old.routes, source.routes)
                    nodes[next] = (; distance, routes, unknown=min(unknown, old.unknown))
                end
            end
        end
        # Finish even the layer that first reaches stop, so tied suffixes
        # all contribute. No earlier queue entries are needed again.
        layer, following = following, layer
    end
    return nodes
end

"""
    plan_gridworld_detour(explorer::GridWorldExplorer; prefer_interior=false)

Plan one move around observed walls. Unknown cells are provisionally open.
`lower_bound` is the shortest distance on this optimistic map. For each
first direction on a shortest route, `choices` reports the number of such
routes (saturated at `typemax(Int)`) and the fewest unknown cells on any
of them. Prefer more routes, then fewer unknowns, then north, east, south,
west. Counts are not independent alternatives or success probabilities.

Set `prefer_interior=true` to prefer an affordable route inside the first
`width` columns and `height` rows known to exist from open cells and the goal.
An unseen exit may lie outside this rectangle. If the restricted search
fails, keep the original move. With hidden dimensions a ready detour
reports `interior` with the inferred `extent`, restricted `status` and
`lower_bound`, and the `original_direction` before this preference.
`choices` describes the selected search. The top-level `lower_bound`
always describes the full search. Public dimensions disable the preference.

Only `:ready` issues an action, always through an observed open exit. Replan
after each move. An optimistic route can disappear with new observations.
If the rectangle around the observations and goal, including a one-cell
margin clipped to any public dimensions, exceeds 65,536 cells, use the
frontier policy for that decision
(`method=:frontier`, `choices=nothing`) instead of searching the rectangle.
"""
plan_gridworld_detour(explorer::GridWorldExplorer; prefer_interior::Bool=false) =
    _gridworld_route_decision(explorer, nothing, :detour, nothing, prefer_interior)

function _gridworld_detour_decision(explorer, prior, bounds=_gridworld_detour_bounds(explorer))
    obs = explorer.observation
    if !_gridworld_detour_fits(bounds)
        plan = _gridworld_exploration_decision(explorer, prior)
        return (; plan..., method=:frontier, choices=nothing)
    end
    choices = @NamedTuple{direction::String, routes::Int, unknown::Int}[]
    action = nothing
    lower_bound = obs.success ? 0 : nothing
    status = obs.success ? :succeeded : :exhausted
    if !obs.terminal
        nodes = _gridworld_detour_distances(explorer, bounds)
        here = get(nodes, explorer.position, nothing)
        if isnothing(here)
            status = :unreachable
        else
            lower_bound = here.distance
            status = lower_bound <= explorer.remaining ? :ready : :insufficient_budget
            for direction in GRIDWORLD_DIRECTIONS
                next = _gridworld_target(explorer.position, direction)
                get(explorer.passable, next, false) || continue
                node = get(nodes, next, nothing)
                isnothing(node) && continue
                node.distance + 1 == lower_bound || continue
                push!(choices, (; direction, node.routes, node.unknown))
            end
            if status === :ready
                best = argmin(c -> (-c.routes, c.unknown), choices)
                action = AgentEnvironmentAction("move", best.direction)
            end
        end
    end
    return (; status, action, lower_bound, choices, method=:detour, remaining_actions=explorer.remaining,
            visited_cells=length(explorer.visited), explorer.position, explorer.goal, obs.state_sha256)
end
