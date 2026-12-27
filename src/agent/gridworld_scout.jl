# Every optimistic shortest route from the restart position visits exactly
# one cell per layer. A singleton layer is compulsory on those routes. Use
# sets, not counts of paths, so saturation cannot turn a fork into a singleton.
function _gridworld_scout_targets(explorer, start, budget)
    bounds = _gridworld_detour_bounds(explorer)
    _gridworld_detour_fits(bounds) || return nothing
    nodes = _gridworld_detour_distances(explorer, bounds, start)
    origin = get(nodes, start, nothing)
    (isnothing(origin) || origin.distance > budget || origin.unknown == 0) && return nothing

    layer = Set([start])
    following = Set{_GridCell}()
    targets = Dict{_GridCell,Int}()
    for depth in 1:(origin.distance - 1)
        empty!(following)
        for cell in layer, direction in GRIDWORLD_DIRECTIONS
            next = _gridworld_target(cell, direction)
            node = get(nodes, next, nothing)
            !isnothing(node) && node.distance == origin.distance - depth && push!(following, next)
        end
        if length(following) == 1
            target = only(following)
            # The first observation of a cell must be made from a neighbor.
            haskey(explorer.passable, target) || (targets[target] = depth - 1)
        end
        layer, following = following, layer
    end
    isempty(targets) && return nothing
    return (; targets, restart_steps=origin.distance)
end

# Search only confirmed open cells. Reserve one action because a terminal
# observation hides exits. Prefer the nearest viewpoint, then more targets,
# then queue order. Dispatch just one move and reassess after observing it.
function _gridworld_scout_viewpoint(explorer, targets, limit)
    queue = [(explorer.position, 0, "")]
    seen = Set([explorer.position])
    head = 1
    best = nothing
    while head <= length(queue)
        cell, distance, first_move = queue[head]
        head += 1
        distance >= limit && break
        !isnothing(best) && distance >= best.distance && break
        for direction in GRIDWORLD_DIRECTIONS
            via = _gridworld_target(cell, direction)
            (via in seen || via == explorer.goal || !get(explorer.passable, via, false)) && continue
            push!(seen, via)
            move = distance == 0 ? direction : first_move
            steps = distance + 1
            push!(queue, (via, steps, move))
            probes = @NamedTuple{cell::_GridCell, restart_distance::Int}[]
            for side in GRIDWORLD_DIRECTIONS
                target = _gridworld_target(via, side)
                restart_distance = get(targets, target, 0)
                2 * steps < restart_distance || continue
                push!(probes, (; cell=target, restart_distance))
            end
            if !isempty(probes) && (isnothing(best) || length(probes) > length(best.probes))
                best = (; via, distance=steps, move, probes)
            end
        end
    end
    return best
end

function _gridworld_scout_decision(explorer, plan, start, budget, allowance)
    limit = min(allowance, explorer.remaining - 1)
    limit > 0 || return plan
    route = _gridworld_scout_targets(explorer, start, budget)
    isnothing(route) && return plan
    view = _gridworld_scout_viewpoint(explorer, route.targets, limit)
    isnothing(view) && return plan
    scout = (; view.via, view.distance, view.probes, route.restart_steps, allowance)
    return (; status=:ready, action=AgentEnvironmentAction("move", view.move), method=:scout,
            scout, plan.lower_bound, plan.remaining_actions, plan.visited_cells,
            plan.position, plan.goal, plan.state_sha256)
end
