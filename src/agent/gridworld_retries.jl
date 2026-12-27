# A failed attempt can end at a nonterminal observation. In particular,
# the last view may be the only evidence that a branch is a dead end.
function _remember_gridworld_attempt!(views, lookup, initial, transitions, spec_sha256, attempt)
    for i in 0:length(transitions)
        obs = i == 0 ? initial : transitions[i].observation
        obs.terminal && break
        view = _exploration_observation(obs, spec_sha256)
        haskey(lookup, view.position) && continue
        push!(views, (; attempt, source_step=i, view.position, legal_actions=String.(view.legal)))
        lookup[view.position] = length(views)
    end
end

"""
    run_gridworld_retries(spec::GridWorldSpec; max_attempts=3, strategy=:frontier, unknown_cost=nothing)

Explore the same deterministic GridWorld from its original start at most
`max_attempts` times, including the first try. Each attempt has a fresh
simulator, safety adapter and full `spec.max_actions` budget. The first uses
only its own observations. Later attempts also use nonterminal views from
earlier attempts. The default `:frontier` policy follows the original local
exploration rule. Set `strategy=:detour` to use [`plan_gridworld_detour`](@ref)
both during exploration and at each restart. Nothing is written to a journal
and no live environment is reset.

Use `strategy=:tradeoff` to compare steps against unknown cells with
[`plan_gridworld_tradeoff`](@ref). Only this strategy accepts a nonnegative
integer `unknown_cost` (default 1).

Return the audited `attempts`, total `verified_outcomes` across all attempts,
and deduplicated `views` with their first `attempt` and zero-based `source_step`.
Each attempt's `prior_views` counts the prefix of `views` available at its
start. With `:frontier`, a frame's nonempty `view_index` can refer only to that prefix.

After failure, `restart_plan` checks a fresh start against the accumulated
observations. Stop if no possible route remains (`:unreachable`) or even the
optimistic route exceeds a fresh budget (`:insufficient_budget`). If another
try is possible but the limit was reached, return `:attempt_limit` without
claiming failure is inevitable. Success returns `:succeeded` and no restart plan.
"""
function run_gridworld_retries(spec::GridWorldSpec; max_attempts=3, strategy::Symbol=:frontier, unknown_cost=nothing)
    strategy in (:frontier, :detour, :tradeoff) ||
        throw(ArgumentError("strategy must be :frontier, :detour or :tradeoff"))
    unknown_cost = _gridworld_unknown_cost(strategy, unknown_cost)
    limit = _strict_host_int(max_attempts, "max_attempts")
    limit > 0 || throw(ArgumentError("max_attempts must be positive"))
    _validate_environment_memory_spec(spec)
    initial = observe_agent_environment(GridWorldEnvironment(spec))
    attempts = NamedTuple[]
    views = NamedTuple[]
    lookup = Dict{_GridCell,Int}()
    verified_outcomes = 0
    restart_plan = nothing
    status = :attempt_limit
    for attempt in 1:limit
        frames = NamedTuple[]
        guidance = (; views, lookup, frames, strategy, unknown_cost)
        run = _run_gridworld_navigation(spec, nothing, true; guidance)
        verified_outcomes = Base.checked_add(verified_outcomes, run.verified_outcomes)
        prior_views = length(views)
        push!(attempts, (; run..., frames, prior_views))
        _remember_gridworld_attempt!(views, lookup, initial, run.transitions, spec.sha256, attempt)
        if run.success
            status = :succeeded
            restart_plan = nothing
            break
        end

        # Distinguish the remaining budget *here* from the full budget
        # at the start. A failed step can rule out all further attempts.
        explorer = _gridworld_seeded_explorer(initial, spec.sha256, views)
        restart_plan = _gridworld_guided_decision(explorer, lookup, strategy, unknown_cost)
        if restart_plan.status !== :ready
            status = restart_plan.status
            break
        end
        # From a ready start, following shortest known prefixes must reach
        # a new observation or the goal before another attempt is needed.
        length(views) > prior_views || error("GridWorld retry learned no new observations")
    end
    return (; status, success=status === :succeeded, attempts, views, verified_outcomes, restart_plan)
end
