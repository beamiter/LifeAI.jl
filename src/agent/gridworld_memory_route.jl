# A successful recorded move certifies both directions on a static GridWorld.
# An episode move is evidence only after replay against the same specification.
struct _GridWorldEdge
    memory_id::Union{Nothing,String}
    source_step::Int
    reversed::Bool
end

function _record_gridworld_edges!(edges, start, transitions, memory_id)
    position = start
    for transition in transitions
        transition.accepted || continue
        target = _gridworld_target(position, transition.action.value)
        # When several records cover the same edge, cite the earliest hit.
        get!(edges, (position, target), _GridWorldEdge(memory_id, transition.step, false))
        get!(edges, (target, position), _GridWorldEdge(memory_id, transition.step, true))
        position = target
    end
    return nothing
end

function _replay_gridworld_prefix(environment)
    scratch = GridWorldEnvironment(environment.spec)
    for recorded in environment.transitions
        actual = step_agent_environment!(scratch, recorded.action)
        actual == recorded || throw(ArgumentError("GridWorld history differs from replay at step $(actual.step)"))
    end
    scratch.position == environment.position && scratch.actions == environment.actions &&
        scratch.terminal == environment.terminal && scratch.success == environment.success ||
        throw(ArgumentError("GridWorld current state differs from its history"))
    return scratch
end

"""
    plan_gridworld_memory_route(environment, context; store=nothing)
    plan_gridworld_memory_route(spec, context; store=nothing)

Plan from the current position or a fresh `GridWorldSpec`. Revalidate every
memory hit against the active spec, replay the current episode, and search
only the accepted moves in these histories. Moves are reversible in this
deterministic grid. The shortest known route may be longer than the map
oracle's route. Ties follow north, east, south, west. Pass `store` to bind
the context to a particular journal snapshot.

Only `:ready` returns nonempty `steps`. Each step gives a `direction`, the
`memory_id` (`nothing` for the current episode), its one-based `source_step`,
and whether that move is `reversed`. An episode already at its goal returns
`:succeeded`. A failed terminal episode returns `:exhausted`. If the shortest
known route no longer fits, return `:insufficient_budget`. Compare
`required_steps` to `remaining_actions` to see the shortfall.

Planning never changes the live environment or writes memory. Check the
returned `state_sha256` before acting and replan after any deviation.
"""
function plan_gridworld_memory_route(
    environment::GridWorldEnvironment,
    context::AgentMemoryContext;
    store::Union{Nothing,AgentMemoryStore}=nothing,
)
    validate_agent_memory_context(context; store)
    spec = environment.spec
    edges = Dict{Tuple{NTuple{2,Int},NTuple{2,Int}},_GridWorldEdge}()
    for hit in context.hits
        replay = _verified_gridworld_replay(_environment_memory_record(hit), spec)
        _record_gridworld_edges!(edges, spec.start, replay.transitions, hit.id)
    end
    scratch = _replay_gridworld_prefix(environment)
    _record_gridworld_edges!(edges, spec.start, scratch.transitions, nothing)
    route = _gridworld_bfs(spec, scratch.position) do position, _, target
        haskey(edges, (position, target))
    end
    remaining = spec.max_actions - scratch.actions
    status = if scratch.success
        :succeeded
    elseif scratch.terminal
        :exhausted
    elseif length(route) > remaining
        :insufficient_budget
    else
        :ready
    end
    state = observe_agent_environment(scratch)
    steps = map(status === :ready ? route : String[]) do direction
        before = scratch.position
        transition = step_agent_environment!(scratch, AgentEnvironmentAction("move", direction))
        transition.accepted || error("verified GridWorld route encountered a blocked edge")
        edge = edges[(before, scratch.position)]
        (; direction, edge.memory_id, edge.source_step, edge.reversed)
    end
    status === :ready && !scratch.success && error("verified GridWorld route missed the goal")
    return (; task_id=spec.id, spec_sha256=spec.sha256, state_sha256=state.state_sha256,
            context_sha256=context.rendered_sha256, status, remaining_actions=remaining,
            required_steps=length(route), steps)
end

plan_gridworld_memory_route(spec::GridWorldSpec, context::AgentMemoryContext; kwargs...) =
    plan_gridworld_memory_route(GridWorldEnvironment(spec), context; kwargs...)
