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

function _run_gridworld_navigation(spec, plan, explore_on_miss)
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
    if isnothing(plan) || (plan.status === :no_known_route && explore_on_miss)
        mode = :explore
        explorer = GridWorldExplorer(initial; spec_sha256=spec.sha256)
        decision = plan_gridworld_exploration(explorer)
        while decision.status === :ready
            update_gridworld_explorer!(explorer, dispatch(decision.action))
            decision = plan_gridworld_exploration(explorer)
        end
        status = decision.status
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
