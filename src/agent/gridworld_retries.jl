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
    run_gridworld_retries(spec::GridWorldSpec; max_attempts=3, strategy=:frontier,
                          retry_strategy=strategy, unknown_cost=nothing, scout_steps=0,
                          known_size=nothing, prefer_interior=false)

Explore the same deterministic GridWorld from its original start at most
`max_attempts` times, including the first try. Each attempt has a fresh
simulator, safety adapter and full `spec.max_actions` budget. The first uses
no previous observations. Later attempts also use nonterminal views from
earlier attempts. The default `:frontier` policy follows the original local
exploration rule. Set `strategy=:detour` to use [`plan_gridworld_detour`](@ref)
both during exploration and at each restart. Nothing is written to a journal
and no live environment is reset.

If the dimensions are public, supply `known_size=(width, height)` matching
the specification. It applies to every attempt, scout and restart plan.
By default the policy receives no upper bounds.
With `prefer_interior=true`, attempts using `:tradeoff` or `:detour`
prefer routes within the dimensions confirmed so far. This also applies
to the restart plan. See [`plan_gridworld_detour`](@ref) for frame fields.
Scout decisions and proofs of failure always use the full search.

Set `retry_strategy` to use a different policy from attempt two onward.
It also determines `restart_plan`, even when the attempt limit is reached.
Either policy may use `:tradeoff` to compare steps against unknown cells
with [`plan_gridworld_tradeoff`](@ref). The nonnegative integer `unknown_cost`
(default 1) applies only to those attempts.

Set `scout_steps` to a positive integer to spend at most that many unused
moves **per failed attempt** on observations for a later attempt. Never
increase the action budget or scout on the last attempt. A scout frame
has `method=:scout` and a ready action even though the current goal distance
`lower_bound` exceeds the remaining budget. Its `scout` field records the
known viewpoint `via`, distance to it, candidate `probes`, optimistic
`restart_steps` and remaining scout allowance before the move.

Only probe unknown cells shared by all optimistic shortest routes from
the start. A round trip to the viewpoint must be shorter than the lower
bound on observing the target from a fresh start. Replan every step.
There is no guarantee of reduced movement or fewer attempts. Scouting
is disabled by default and skipped beyond the detour search area limit.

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
function run_gridworld_retries(
    spec::GridWorldSpec; max_attempts=3, strategy::Symbol=:frontier,
    retry_strategy::Symbol=strategy, unknown_cost=nothing, scout_steps=0,
    known_size=nothing,
    prefer_interior::Bool=false,
)
    strategy in (:frontier, :detour, :tradeoff) ||
        throw(ArgumentError("strategy must be :frontier, :detour or :tradeoff"))
    retry_strategy in (:frontier, :detour, :tradeoff) ||
        throw(ArgumentError("retry_strategy must be :frontier, :detour or :tradeoff"))
    prefer_interior && strategy === retry_strategy === :frontier &&
        throw(ArgumentError("prefer_interior requires :detour or :tradeoff"))
    cost_policy = retry_strategy === :tradeoff ? :tradeoff : strategy
    unknown_cost = _gridworld_unknown_cost(cost_policy, unknown_cost)
    allowance = _strict_host_int(scout_steps, "scout_steps")
    allowance >= 0 || throw(ArgumentError("scout_steps must be nonnegative"))
    limit = _strict_host_int(max_attempts, "max_attempts")
    limit > 0 || throw(ArgumentError("max_attempts must be positive"))
    _validate_environment_memory_spec(spec)
    known_size = _gridworld_public_size(known_size, spec)
    initial = observe_agent_environment(GridWorldEnvironment(spec))
    attempts = NamedTuple[]
    views = NamedTuple[]
    lookup = Dict{_GridCell,Int}()
    verified_outcomes = 0
    restart_plan = nothing
    status = :attempt_limit
    for attempt in 1:limit
        frames = NamedTuple[]
        current = attempt == 1 ? strategy : retry_strategy
        guidance = (; views, lookup, frames, strategy=current, unknown_cost)
        available = attempt < limit ? allowance : 0
        run = _run_gridworld_navigation(spec, nothing, true; guidance, known_size,
                                        prefer_interior, scout_steps=available)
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
        explorer = _gridworld_seeded_explorer(initial, spec.sha256, views, known_size)
        restart_plan = _gridworld_guided_decision(explorer, lookup, retry_strategy, unknown_cost,
                                                    prefer_interior)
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
