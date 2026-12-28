# The two reverse searches have different labels but the same geometry.
# For nearby endpoints in a large surveyed rectangle a sparse search can
# finish after touching just a few cells. Otherwise use local coordinates
# and do not hash both the wall map and the label map for every edge.
struct _GridWorldRouteTable{T}
    xmin::Int
    ymin::Int
    terrain::Matrix{Int8}   # -1 blocked, 0 unobserved, 1 open
    labels::Matrix{Union{Nothing,T}}
end

@inline _gridworld_local(t, p) = (p[1] - t.xmin + 1, p[2] - t.ymin + 1)

@inline function Base.get(t::_GridWorldRouteTable, p::_GridCell, default)
    x, y = _gridworld_local(t, p)
    checkbounds(Bool, t.labels, x, y) || return default
    label = t.labels[x,y]
    return isnothing(label) ? default : label
end

@inline Base.getindex(t::_GridWorldRouteTable{T}, p::_GridCell) where T =
    t.labels[_gridworld_local(t, p)...]::T
@inline function Base.setindex!(t::_GridWorldRouteTable, label, p::_GridCell)
    t.labels[_gridworld_local(t, p)...] = label
    return t
end

@inline _gridworld_terrain(t::_GridWorldRouteTable, explorer, p) = t.terrain[_gridworld_local(t, p)...]
@inline function _gridworld_terrain(t::Dict, explorer, p)
    open = get(explorer.passable, p, nothing)
    return isnothing(open) ? 0 : open ? 1 : -1
end

const _GRIDWORLD_OFFSETS = map(_gridworld_delta, GRIDWORLD_DIRECTIONS)

# A past observation may have closed off the goal completely. In that
# case the reverse search will touch only its seed, even on a large map.
function _gridworld_isolated_goal(explorer, bounds)
    (; xmin, xmax, ymin, ymax) = bounds
    for delta in _GRIDWORLD_OFFSETS
        p = explorer.goal .+ delta
        xmin <= p[1] <= xmax && ymin <= p[2] <= ymax || continue
        get(explorer.passable, p, true) && return false
    end
    return true
end

# Called only after the 65,536-cell area check. Subtract the local origin
# before adding 1, so even a rectangle ending at typemax(Int) fits.
function _gridworld_route_table(explorer, bounds, start, seed::T) where T
    (; xmin, xmax, ymin, ymax) = bounds
    w, h = xmax - xmin + 1, ymax - ymin + 1
    gx, gy = explorer.goal
    d = abs(start[1] - gx) + abs(start[2] - gy)
    # The Manhattan diamond is a rough estimate of work, never a bound
    # on the search. At d >= 128 the entire allowed area fits in 4d².
    if w * h > 1024 && ((d < 128 && w * h > 4 * d * d) || _gridworld_isolated_goal(explorer, bounds))
        return Dict(explorer.goal => seed)
    end
    terrain = zeros(Int8, w, h)
    labels = fill!(Matrix{Union{Nothing,T}}(undef, w, h), nothing)
    table = _GridWorldRouteTable(xmin, ymin, terrain, labels)
    for (p, open) in explorer.passable
        xmin <= p[1] <= xmax && ymin <= p[2] <= ymax || continue
        terrain[_gridworld_local(table, p)...] = open ? 1 : -1
    end
    table[explorer.goal] = seed
    return table
end
