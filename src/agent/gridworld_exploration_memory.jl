"""
    gridworld_exploration_memory_policy()

Admit a successful local exploration using a single fresh
[`SafeEnvironmentAdapter`](@ref) for the whole episode. Every request must be
executed exactly once and agree with both the simulator and the deterministic
[`GridWorldExplorer`](@ref) decision at that step. Pass the adapter, original
spec, stable `run_id` and this policy to [`append_agent_environment_events!`](@ref)
after the run. Planning, replay and inspection never write to the journal.

The journal retains the original actions (including detours), the policy and
replay evidence. The adapter audit is checked at admission and stays with the
caller. On reload the policy and transitions can be replayed independently.
"""
gridworld_exploration_memory_policy() =
    AgentEnvironmentMemoryPolicy(_GRIDWORLD_EXPLORATION_POLICY)

# Always reconstruct the policy from observations. Neither the live explorer's
# mutable map nor later observations are available when checking a decision.
function _matches_gridworld_exploration(initial, spec_sha256, transitions)
    explorer = GridWorldExplorer(initial; spec_sha256)
    for transition in transitions
        plan_gridworld_exploration(explorer).action == transition.action || return false
        update_gridworld_explorer!(explorer, transition)
    end
    return explorer.observation.success
end

function _agent_environment_memory_selection(
    adapter::SafeEnvironmentAdapter{GridWorldEnvironment},
    spec::GridWorldSpec;
    run_id::AbstractString,
    policy::AgentEnvironmentMemoryPolicy,
)
    policy.name === _GRIDWORLD_EXPLORATION_POLICY ||
        throw(ArgumentError("exploration adapters require the exploration memory policy"))
    id = _environment_memory_run_id(run_id)
    _validate_environment_memory_spec(spec)
    reject(reason) = (; events=AgentEnvironmentMemoryEvent[], reason, validated=nothing)
    # Capture an independent replay while dispatch is excluded. Never hold
    # the adapter lock while appending to the journal.
    snapshot = lock(adapter.dispatch_lock) do
        env = adapter.environment
        env.spec == spec || throw(ArgumentError("exploration adapter specification mismatch"))
        audit = verify_safe_adapter_audit(safe_adapter_audit_payload(adapter))
        audit.verified_outcomes == adapter.sequence ||
            throw(ArgumentError("exploration action audit length mismatch"))
        if audit.estop_active || audit.verified_events != 0 ||
           any(o -> o.status !== :executed || o.failure_mode !== :none ||
                    !isnothing(o.replayed_from_sequence) || !isnothing(o.error) ||
                    o.estop_triggered, adapter.audit_log)
            return nothing
        end
        audit.verified_outcomes == length(env.transitions) ||
            throw(ArgumentError("exploration includes unaudited moves"))
        for (outcome, transition) in zip(adapter.audit_log, env.transitions)
            outcome.transition == transition && outcome.request.action == transition.action ||
                throw(ArgumentError("exploration action does not match the adapter audit"))
        end
        return _replay_gridworld_prefix(env)
    end
    isnothing(snapshot) && return reject("policy_requires_clean_adapter_audit")
    snapshot.terminal || return reject("policy_requires_terminal_episode")
    snapshot.success || return reject("policy_requires_successful_episode")
    transitions = snapshot.transitions
    all(t -> t.accepted, transitions) || return reject("policy_rejects_blocked_actions")
    initial = observe_agent_environment(GridWorldEnvironment(spec))
    _matches_gridworld_exploration(initial, spec.sha256, transitions) ||
        return reject("policy_requires_exploration_decisions")
    final = observe_agent_environment(snapshot)
    evidence = _gridworld_success_evidence(spec, initial, final, transitions, policy.name)
    validated = (; evidence..., final_observation=final, actions=[t.action.value for t in transitions])
    return _admit_gridworld_episode(spec, id, policy, validated)
end
