# This policy receives local observations and an opaque spec fingerprint only.
# The simulator, its dimensions, wall list and oracle stay outside the policy.
const _GridCell = NTuple{2,Int}

"""
    GridWorldExplorer(initial::AgentEnvironmentObservation; spec_sha256)

Start a single-episode explorer from a trusted full observation at step zero.
Use the specification fingerprint to check state digests without supplying
the map. Feed each actual transition to [`update_gridworld_explorer!`](@ref),
including blocked moves or deviations from the proposed action.

Digest and consistency checks detect broken histories. They cannot authenticate
an untrusted sensor or establish the contents of unseen parts of the map.
"""
mutable struct GridWorldExplorer
    spec_sha256::String
    observation::AgentEnvironmentObservation
    position::_GridCell
    goal::_GridCell
    remaining::Int
    visited::Set{_GridCell}
    passable::Dict{_GridCell,Bool}

    function GridWorldExplorer(initial::AgentEnvironmentObservation; spec_sha256::AbstractString)
        occursin(r"^[0-9a-f]{64}\z", spec_sha256) ||
            throw(ArgumentError("invalid GridWorld specification fingerprint"))
        _agent_environment_id(initial.task_id)
        view = _exploration_observation(initial, spec_sha256)
        initial.step == 0 && !initial.terminal ||
            throw(ArgumentError("exploration requires a fresh nonterminal observation"))
        explorer = new(String(spec_sha256), initial, view.position, view.goal, view.remaining,
                       Set{_GridCell}(), Dict(view.goal => true))
        return _record_gridworld_view!(explorer, initial, view)
    end
end

function _exploration_observation(observation, spec_sha256)
    v = _validate_environment_memory_observation(observation, spec_sha256)
    v.row["schema_version"] === AGENT_ENVIRONMENT_FORMAT_VERSION ||
        throw(ArgumentError("invalid GridWorld schema version"))
    all(>(0), v.position) && all(>(0), v.goal) ||
        throw(ArgumentError("invalid GridWorld coordinates"))
    remaining = Int(v.row["remaining_actions"])
    legal = v.row["legal_actions"]
    v.success == (v.position == v.goal) && v.terminal == (v.success || remaining == 0) &&
        (!v.terminal || isempty(legal)) ||
        throw(ArgumentError("inconsistent GridWorld terminal observation"))
    return (; v.position, v.goal, remaining, legal)
end

# Check all four reports before committing any part of an observation.
function _merge_gridworld_neighbors!(passable, position, legal)
    for direction in GRIDWORLD_DIRECTIONS
        neighbor = _gridworld_target(position, direction)
        open = direction in legal
        (!open || all(>(0), neighbor)) && get(passable, neighbor, open) == open ||
            throw(ArgumentError("contradictory GridWorld observation at $neighbor"))
    end
    for direction in GRIDWORLD_DIRECTIONS
        passable[_gridworld_target(position, direction)] = direction in legal
    end
end

function _record_gridworld_view!(explorer, observation, view)
    # Terminal observations omit all directions, even when neighbors are open.
    observation.terminal || _merge_gridworld_neighbors!(explorer.passable, view.position, view.legal)
    push!(explorer.visited, view.position)
    explorer.passable[view.position] = true
    explorer.observation = observation
    explorer.position = view.position
    explorer.remaining = view.remaining
    return explorer
end

"""
    update_gridworld_explorer!(explorer, transition)

Check one simulator transition against the current local view, then incorporate
its newly revealed neighbors. Duplicate, out-of-order or inconsistent input
throws before changing the explorer.
"""
function update_gridworld_explorer!(explorer::GridWorldExplorer, t::AgentEnvironmentTransition)
    previous = explorer.observation
    obs = t.observation
    !previous.terminal && t.step == previous.step + 1 == obs.step &&
        t.before_state_sha256 == previous.state_sha256 && t.after_state_sha256 == obs.state_sha256 &&
        obs.task_id == previous.task_id && t.action.name == "move" ||
        throw(ArgumentError("invalid GridWorld transition chain"))
    view = _exploration_observation(obs, explorer.spec_sha256)
    target = _gridworld_target(explorer.position, t.action.value)
    accepted = explorer.passable[target]
    reason = obs.success ? "goal_reached" : accepted ? "moved" : "blocked"
    t.accepted == accepted && t.reason == reason &&
        view.position == (accepted ? target : explorer.position) &&
        view.goal == explorer.goal && view.remaining == explorer.remaining - 1 ||
        throw(ArgumentError("GridWorld transition disagrees with the local view"))
    payload = _gridworld_transition_payload(t.step, t.action, t.accepted, t.reason,
        t.before_state_sha256, t.after_state_sha256, obs)
    _sha256_hex(String(JSON3.write(payload))) == t.sha256 ||
        throw(ArgumentError("GridWorld transition digest mismatch"))
    return _record_gridworld_view!(explorer, obs, view)
end

# Every path to the unseen goal must enter some unvisited open cell. Find
# the cheapest known prefix to each such frontier, then add a lower bound
# on the unseen suffix. Only expand cells whose exits have been observed.
function _gridworld_frontier(explorer, prior)
    seen = Set([explorer.position])
    queue = [(explorer.position, 0, "")]
    best = nothing
    head = 1
    while head <= length(queue)
        position, cost, first_move = queue[head]
        head += 1
        for direction in GRIDWORLD_DIRECTIONS
            cell = _gridworld_target(position, direction)
            (cell in seen || !explorer.passable[cell]) && continue
            push!(seen, cell)
            move = cost == 0 ? direction : first_move
            # Even a previously surveyed goal must be entered in this run.
            if cell != explorer.goal && (cell in explorer.visited ||
                    (prior !== nothing && haskey(prior, cell)))
                push!(queue, (cell, cost + 1, move))
            else
                distance = abs(widen(cell[1]) - explorer.goal[1]) + abs(widen(cell[2]) - explorer.goal[2])
                rank = (cost + 1 + distance, distance)
                if isnothing(best) || rank < best.rank
                    best = (; rank, cell, move, from=position)
                end
            end
        end
    end
    return best
end

"""
    plan_gridworld_exploration(explorer)

Return one legal `action` towards a reachable, unvisited `frontier` cell.
Minimize known travel plus Manhattan distance to the goal, then remaining
Manhattan distance, breaking ties in BFS order (north, east, south, west).
`lower_bound` is optimistic and does not promise arrival within budget.

Only `:ready` proposes an action. Other states are `:succeeded`, `:exhausted`,
`:unreachable` (no frontier), and `:insufficient_budget` (even the lower bound
exceeds the remaining actions). Planning has no side effects.
"""
plan_gridworld_exploration(explorer::GridWorldExplorer) =
    _gridworld_exploration_decision(explorer, nothing)

function _gridworld_exploration_decision(explorer, prior)
    obs = explorer.observation
    best = obs.terminal ? nothing : _gridworld_frontier(explorer, prior)
    bound = isnothing(best) ? (obs.success ? 0 : nothing) : first(best.rank)
    status = if obs.success
        :succeeded
    elseif obs.terminal
        :exhausted
    elseif isnothing(best)
        :unreachable
    elseif bound > explorer.remaining
        :insufficient_budget
    else
        :ready
    end
    action = status === :ready ? AgentEnvironmentAction("move", best.move) : nothing
    plan = (; status, action, frontier=isnothing(best) ? nothing : best.cell,
            lower_bound=bound, remaining_actions=explorer.remaining,
            visited_cells=length(explorer.visited), explorer.position, explorer.goal,
            obs.state_sha256)
    isnothing(prior) && return plan
    from = isnothing(best) ? nothing : best.from
    view_index = isnothing(from) || from in explorer.visited ? nothing : prior[from]
    return (; plan..., frontier_from=from, view_index)
end
