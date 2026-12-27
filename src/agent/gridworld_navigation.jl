"""
    run_gridworld_navigation(spec, context; store, source_specs, explore_on_miss=true)
    run_gridworld_navigation(spec)

Run a fresh in-memory GridWorld through its safety adapter. With a selected
context, first call [`plan_gridworld_transfer`](@ref). Follow a complete
verified route, or use local exploration from the initial observation when
the recorded edges do not connect the endpoints. Set `explore_on_miss=false`
to abstain in that case. An over-budget route always abstains. Invalid
evidence throws before dispatch and never triggers exploration. With no
context argument, use only local exploration.

Return `mode` (`:transfer`, `:explore`, or `:abstain`), the original `plan`
(`nothing` without memory), final `status`, `success`, `path`, actual
`transitions` and an independently verifiable adapter `audit`. Execution
does not write to memory or access a caller-owned live environment.
"""
function run_gridworld_navigation(
    spec::GridWorldSpec,
    context::AgentMemoryContext;
    store::AgentMemoryStore,
    source_specs::AbstractDict,
    explore_on_miss::Bool=true,
)
    plan = plan_gridworld_transfer(spec, context; store, source_specs)
    return _run_gridworld_navigation(spec, plan, explore_on_miss)
end

function run_gridworld_navigation(spec::GridWorldSpec)
    _validate_environment_memory_spec(spec)
    return _run_gridworld_navigation(spec, nothing, true)
end

function _gridworld_seeded_explorer(initial, spec_sha256, views, known_size)
    explorer = GridWorldExplorer(initial; spec_sha256, known_size)
    for view in views
        # A one-move survey has no second nonterminal view from
        # which to infer that its own start cell was open.
        explorer.passable[view.position] = true
        _merge_gridworld_neighbors!(explorer, view.position, view.legal_actions)
    end
    return explorer
end

function _gridworld_guided_decision(explorer, prior, strategy, unknown_cost, prefer_interior)
    strategy in (:tradeoff, :detour) &&
        return _gridworld_route_decision(explorer, prior, strategy, unknown_cost, prefer_interior)
    strategy === :lookahead && return plan_gridworld_lookahead(explorer)
    return _gridworld_exploration_decision(explorer, prior)
end

function _run_gridworld_navigation(spec, plan, explore_on_miss; guidance=nothing, scout_steps=0,
                                   known_size=nothing, prefer_interior=false)
    env = GridWorldEnvironment(spec)
    # One key per move, including tasks longer than the default cache limit.
    policy = ActionSafetyPolicy(; max_idempotency_entries=spec.max_actions)
    adapter = SafeEnvironmentAdapter(env; policy)
    initial = observe_agent_environment(adapter)
    path = [spec.start]
    function dispatch(action)
        transition = step_agent_environment!(adapter, action;
            idempotency_key="navigation-$(env.actions + 1)")
        transition.accepted || error("unexpected blocked GridWorld navigation move")
        push!(path, env.position)
        return transition
    end
    local status
    if isnothing(plan) || (plan.status === :no_known_route && explore_on_miss)
        mode = isnothing(guidance) ? :explore : :guided
        prior = isnothing(guidance) ? nothing : guidance.lookup
        explorer = _gridworld_seeded_explorer(initial, spec.sha256,
            isnothing(guidance) ? () : guidance.views, known_size)
        strategy = isnothing(guidance) ? :frontier : guidance.strategy
        unknown_cost = isnothing(guidance) ? nothing : guidance.unknown_cost
        initial_budget = explorer.remaining
        while true
            decision = _gridworld_guided_decision(explorer, prior, strategy, unknown_cost, prefer_interior)
            if scout_steps > 0 && decision.status === :insufficient_budget
                decision = _gridworld_scout_decision(explorer, decision, first(path),
                                                       initial_budget, scout_steps)
                if decision.status === :ready
                    scout_steps -= 1
                end
            end
            isnothing(guidance) || push!(guidance.frames, decision)
            status = decision.status
            status === :ready || break
            update_gridworld_explorer!(explorer, dispatch(decision.action))
        end
    elseif plan.status === :ready
        mode = :transfer
        initial.state_sha256 == plan.state_sha256 || error("stale transfer plan")
        for step in plan.steps
            dispatch(AgentEnvironmentAction("move", step.direction))
        end
        env.success || error("verified GridWorld transfer missed the goal")
        status = :succeeded
    else
        mode = :abstain
        status = plan.status
    end
    audit = safe_adapter_audit_payload(adapter)
    stats = verify_safe_adapter_audit(audit)
    stats.verified_outcomes == env.actions == length(env.transitions) && !stats.estop_active &&
        env.success == (status === :succeeded) || error("navigation outcome mismatch")
    return (; mode, plan, status, env.success, path, env.transitions, audit, stats.verified_outcomes)
end

"""
    run_gridworld_guided_exploration(spec, context; store, source_specs, strategy=:frontier,
                                    unknown_cost=nothing, known_size=nothing, prefer_interior=false)

Explore a fresh static GridWorld with local observations from verified prior
tasks on the same grid. Supply the same journal and original task mapping as
for [`plan_gridworld_transfer`](@ref). A recorded open exit can guide a move
even if nobody previously took it. This opt-in policy may explore when a
route consisting of traversed edges is missing or too expensive. It never
consults unseen exits, writes memory or operates a caller-owned environment.

If the dimensions are public, pass `known_size=(width, height)` to clip
optimistic search to this rectangle. Dimensions must match the task.
With the default `nothing`, the policy receives no upper bounds.
For `:detour` and `:tradeoff`, set `prefer_interior=true` to favor routes
within the dimensions already established by the observations and goal.
See [`plan_gridworld_detour`](@ref) for the fallback and frame fields.

Use `strategy=:tradeoff` to compare steps against unknown cells with
[`plan_gridworld_tradeoff`](@ref). Only this strategy accepts a nonnegative
integer `unknown_cost` (default 1).

Return the audited navigation result with `mode=:guided`, `plan=nothing`,
source and journal identities, deduplicated nonterminal `views` and one
decision in `frames` per path position. A view's `source_step` is the
observation step (zero at the source start).

With the default `strategy=:frontier`, a frame's `view_index` points
to the remembered observation at `frontier_from` that revealed the selected
frontier, or is `nothing` for a current observation or absent frontier.
Set `strategy=:lookahead` to use [`plan_gridworld_lookahead`](@ref) instead.
Its frames report `optimistic` and `chosen` candidates, using the occupancy
revealed by all observations, without attributing a route to one view.
Set `strategy=:detour` to compare optimistic shortest routes around known
walls with [`plan_gridworld_detour`](@ref).
`visited_cells` counts only positions visited during this run. Decisions
are optimistic and may take detours even if a complete old route exists.
"""
function run_gridworld_guided_exploration(
    spec::GridWorldSpec,
    context::AgentMemoryContext;
    store::AgentMemoryStore,
    source_specs::AbstractDict,
    strategy::Symbol=:frontier,
    unknown_cost=nothing,
    known_size=nothing,
    prefer_interior::Bool=false,
)
    strategy in (:frontier, :lookahead, :detour, :tradeoff) ||
        throw(ArgumentError("strategy must be :frontier, :lookahead, :detour or :tradeoff"))
    prefer_interior && !(strategy in (:detour, :tradeoff)) &&
        throw(ArgumentError("prefer_interior requires :detour or :tradeoff"))
    unknown_cost = _gridworld_unknown_cost(strategy, unknown_cost)
    known_size = _gridworld_public_size(known_size, spec)
    views = NamedTuple[]
    lookup = Dict{_GridCell,Int}()
    sources = _visit_gridworld_sources(spec, context, store, source_specs) do id, source, replay
        # The final observation hides legal actions. The preceding view
        # already identifies the terminal cell as open, not its other exits.
        for i in eachindex(replay.transitions)
            obs = i == 1 ? replay.initial : replay.transitions[i - 1].observation
            view = _exploration_observation(obs, source.sha256)
            haskey(lookup, view.position) && continue
            push!(views, (; memory_id=id, source_step=obs.step, view.position,
                           legal_actions=String.(view.legal)))
            lookup[view.position] = length(views)
        end
    end
    frames = NamedTuple[]
    run = _run_gridworld_navigation(spec, nothing, true; known_size, prefer_interior,
        guidance=(; views, lookup, frames, strategy, unknown_cost))
    return (; run..., context.store_sha256, context_sha256=context.rendered_sha256,
            sources, views, frames)
end
