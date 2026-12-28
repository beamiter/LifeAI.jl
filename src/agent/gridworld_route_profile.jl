# Follow only edges that decrease the remaining distance by one. All
# vertices in a layer are reachable from the start and lead to the goal.
# Reuse the two sets. A visitor that retains a layer must copy it first.
function _gridworld_route_layers(visit, nodes, start, distance)
    layer = Set([start])
    following = Set{_GridCell}()
    for step in 1:(distance - 1)
        empty!(following)
        for cell in layer, delta in _GRIDWORLD_OFFSETS
            next = cell .+ delta
            node = get(nodes, next, nothing)
            if !isnothing(node) && node.distance == distance - step
                push!(following, next)
            end
        end
        visit(step, following)
        layer, following = following, layer
    end
end

"""
    gridworld_route_profile(explorer::GridWorldExplorer)

Describe **all optimistic shortest routes** from the current position using
local observations and any public dimensions. Unknown cells are provisionally
open. This read-only diagnostic does not apply route preferences or move.

For a reachable goal, `layers[step + 1]` lists each possible position after
`step` moves exactly once, sorted by (x, y). It includes the start and goal.
A `mandatory` entry is an intermediate cell shared by every such route.
Its `known` flag means the cell is confirmed open. A longer route can bypass
it. The reported `routes` count saturates at `typemax(Int)`; this never
affects the layers or the mandatory cells.

`:ready` and `:insufficient_budget` both report the full shortest routes.
`:unreachable` reports zero routes. `:succeeded` has one zero-step route.
`:exhausted` and `:search_limit` (rectangle over 65,536 cells) skip the
search and report `nothing` for both `routes` and `lower_bound`.
"""
function gridworld_route_profile(explorer::GridWorldExplorer)
    (; position, goal, remaining, observation) = explorer
    layers = Vector{_GridCell}[]
    mandatory = @NamedTuple{step::Int, position::_GridCell, known::Bool}[]
    report(status, lower_bound, routes) = (; status, lower_bound, routes, layers, mandatory,
                                          position, goal, remaining_actions=remaining,
                                          observation.state_sha256)
    if observation.success
        push!(layers, [position])
        return report(:succeeded, 0, 1)
    end
    observation.terminal && return report(:exhausted, nothing, nothing)
    bounds = _gridworld_detour_bounds(explorer)
    _gridworld_detour_fits(bounds) || return report(:search_limit, nothing, nothing)
    nodes = _gridworld_detour_distances(explorer, bounds)
    origin = get(nodes, position, nothing)
    isnothing(origin) && return report(:unreachable, nothing, 0)

    push!(layers, [position])
    _gridworld_route_layers(nodes, position, origin.distance) do step, layer
        push!(layers, sort!(collect(layer)))
        if length(layer) == 1
            cell = only(layer)
            push!(mandatory, (; step, position=cell, known=haskey(explorer.passable, cell)))
        end
    end
    push!(layers, [goal])
    status = origin.distance <= remaining ? :ready : :insufficient_budget
    return report(status, origin.distance, origin.routes)
end
