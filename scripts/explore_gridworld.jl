#!/usr/bin/env julia
# Offline closed-loop exploration. The HTML player reads recorded decisions only.
module GridWorldExploration
using LifeAI, JSON3

const FIXTURE = joinpath(@__DIR__, "..", "test", "episodes", "episode08_environment_action_loop",
                         "chapter40_deterministic_gridworld", "fixtures", "gridworld_tasks.json")

function fork(; budget=12, detour=true)
    walls = [(2, 2), (3, 2), (4, 2)]
    detour && push!(walls, (3, 1))
    return GridWorldSpec(; id="fork/$budget", width=5, height=3, start=(1, 2), goal=(5, 2),
                         walls, max_actions=budget)
end

explore(spec::GridWorldSpec) = explore(SafeEnvironmentAdapter(GridWorldEnvironment(spec)))

function explore(adapter::SafeEnvironmentAdapter{GridWorldEnvironment})
    spec = adapter.environment.spec
    initial = observe_agent_environment(adapter)
    adapter.sequence == 0 && isempty(adapter.safety_events) && initial.step == 0 ||
        throw(ArgumentError("exploration requires a fresh single-episode adapter"))
    explorer = GridWorldExplorer(initial; spec_sha256=gridworld_spec_fingerprint(spec))
    frames = NamedTuple[]
    while true
        plan = plan_gridworld_exploration(explorer)
        observed = observe_agent_environment(adapter)
        observed.state_sha256 == plan.state_sha256 || error("stale exploration plan")
        legal = JSON3.read(observed.rendered).legal_actions
        push!(frames, (; observed.step, plan.position, plan.frontier, plan.status,
                       plan.lower_bound, plan.remaining_actions, plan.visited_cells,
                       direction=isnothing(plan.action) ? nothing : plan.action.value,
                       legal_actions=String.(legal), plan.state_sha256))
        isnothing(plan.action) && break
        transition = step_agent_environment!(adapter, plan.action;
            idempotency_key="explore-$(observed.step + 1)")
        transition.accepted || error("unexpected blocked move")
        update_gridworld_explorer!(explorer, transition)
    end
    audit = verify_safe_adapter_audit(safe_adapter_audit_payload(adapter))
    audit.verified_outcomes == last(frames).step && !audit.estop_active || error("invalid audit")
    return (; task=spec.id, width=spec.width, height=spec.height, start=spec.start,
            goal=spec.goal, frames, status=last(frames).status, actions=last(frames).step,
            audit.verified_outcomes)
end

function evaluate()
    tasks = load_gridworld_tasks(FIXTURE).tasks
    trials = [explore(task.spec) for task in tasks]
    partition = GridWorldSpec(; id="partition", width=4, height=3, start=(1, 2), goal=(4, 2),
                              walls=[(3, 1), (3, 2), (3, 3)], max_actions=16)
    return (; total=length(trials), successes=count(t -> t.status === :succeeded, trials),
            verified_outcomes=sum(t -> t.verified_outcomes, trials), trials,
            examples=[explore(fork()), explore(fork(; budget=8)), explore(partition)])
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/explore_gridworld.jl [--html | --json]"
    args in (["--help"], ["-h"]) && return println(io, usage)
    isempty(args) || args in (["--html"], ["--json"]) || throw(ArgumentError(usage))
    report = evaluate()
    if args == ["--html"]
        template = read(joinpath(@__DIR__, "gridworld_exploration.html"), String)
        data = replace(JSON3.write(report), "<" => "\\u003c")
        return print(io, replace(template, "__EXPLORATION_DATA__" => data))
    elseif args == ["--json"]
        return println(io, JSON3.write(report))
    end
    println(io, "Chapter 40 exploration: $(report.successes)/$(report.total) reached goal, ",
            "$(report.verified_outcomes) audited moves")
    for trial in (report.trials..., report.examples...)
        println(io, trial.task, " ", trial.status, " after ", trial.actions, " moves: ",
                join((f.direction for f in trial.frames if !isnothing(f.direction)), " "))
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldExploration.main(ARGS)
end
