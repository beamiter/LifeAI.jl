# An observed wall might be outside the map. Only an open cell (including
# the goal) proves that its entire row and column exist in a rectangle.
function _gridworld_open_extent(explorer)
    width, height = explorer.goal
    for ((x,y), open) in explorer.passable
        open || continue
        width = max(width, x)
        height = max(height, y)
    end
    return (width, height)
end

# Reaching a column beyond both endpoints and coming back costs at least
# two extra steps per column. The same argument applies to rows. If even
# the longest nondominated option is shorter, all the winning routes and
# counts survive clipping. Removing dominated routes cannot change them.
function _gridworld_exterior_distance(explorer, extent)
    x, y = explorer.position
    gx, gy = explorer.goal
    direct = abs(widen(x) - gx) + abs(widen(y) - gy)
    slack = min(extent[1] - max(x, gx), extent[2] - max(y, gy))
    return direct + 2 * (widen(slack) + 1)
end

function _gridworld_route_decision(explorer, prior, strategy, cost, prefer_interior)
    bounds = _gridworld_detour_bounds(explorer)
    full = strategy === :tradeoff ?
        _gridworld_tradeoff_decision(explorer, prior, cost; bounds) :
        _gridworld_detour_decision(explorer, prior, bounds)
    (!prefer_interior || !isnothing(explorer.known_size) || full.status !== :ready ||
        full.method === :frontier) && return full

    extent = _gridworld_open_extent(explorer)
    longest = full.method === :tradeoff ? last(full.options).steps : full.lower_bound
    inner = full
    if longest >= _gridworld_exterior_distance(explorer, extent)
        clipped = (; bounds..., xmax=min(bounds.xmax, extent[1]), ymax=min(bounds.ymax, extent[2]))
        inner = strategy === :tradeoff ?
            _gridworld_tradeoff_decision(explorer, prior, cost; bounds=clipped) :
            _gridworld_detour_decision(explorer, prior, clipped)
    end
    # Never use the restricted graph to claim failure, trigger scouting or
    # raise the actual lower bound. An unseen extension could be essential.
    interior = (; extent, inner.status, inner.lower_bound, original_direction=full.action.value)
    selected = inner.status === :ready ? inner : full
    return (; selected..., lower_bound=full.lower_bound, interior)
end
