#!/usr/bin/env julia
module GridWorldGuidance
using LifeAI, JSON3
include("transfer_gridworld_routes.jl")
const Transfer = GridWorldTransfer

function examples()
    grid = Transfer.examples().grid
    survey = GridWorldSpec(; grid..., id="survey", start=(1, 1), goal=(3, 3), max_actions=16)
    early = GridWorldSpec(; grid..., id="early", start=(1, 1), goal=(2, 1), max_actions=16)
    target(budget) = GridWorldSpec(; grid..., id="cross/$budget", start=(1, 2),
                                   goal=(5, 2), max_actions=budget)
    return (; grid, survey, early, target)
end

# Only local observations are emitted. Even the player has no wall list.
function compare(path, source, target)
    learned = only(Transfer.learn(path, [source]))
    store = load_agent_memory_store(path)
    id = learned.memory_id
    context = select_agent_memory_context(store, "cross", [id])
    opts = (; store, source_specs=Dict(id => source))
    transfer = plan_gridworld_transfer(target, context; opts...)
    cold = Transfer.Demo.explore(target)
    run = run_gridworld_guided_exploration(target, context; opts...)
    initial = observe_agent_environment(GridWorldEnvironment(target))
    frames = map(eachindex(run.frames)) do i
        frame = run.frames[i]
        obs = i == 1 ? initial : run.transitions[i - 1].observation
        frame.state_sha256 == obs.state_sha256 || error("inconsistent observation")
        legal_actions = String.(JSON3.read(obs.rendered).legal_actions)
        direction = isnothing(frame.action) ? nothing : frame.action.value
        isnothing(direction) || direction in legal_actions || error("invalid action")
        (; frame.position, frame.status, frame.frontier, frame.lower_bound, frame.frontier_from,
           frame.view_index, frame.visited_cells, obs.step, direction, legal_actions)
    end
    guided = (; frames, run.status, run.verified_outcomes)
    baseline = (; cold.frames, cold.status, cold.verified_outcomes)
    return (; target.width, target.height, target.start, target.goal, target.max_actions,
            source=source.id, source_path=learned.path, transfer=transfer.status, run.views,
            cold=baseline, guided)
end

function evaluate()
    d = examples()
    # Fixed counterexample from the layout sweep. The unseen southern exit
    # initially looks cheaper than continuing through the surveyed corridor.
    grid = (; width=5, height=3, walls=[(2, 2), (2, 3), (4, 1), (4, 2)], max_actions=64)
    old = GridWorldSpec(; grid..., id="corridor", start=(1, 1), goal=(3, 3))
    new = GridWorldSpec(; grid..., id="detour", start=(1, 2), goal=(5, 2))
    return mktempdir() do dir
        trial(name, source, budget) = compare(joinpath(dir, name * ".jsonl"), source, d.target(budget))
        (; survey=trial("survey", d.survey, 10), early=trial("early", d.early, 10),
           tight=trial("tight", d.survey, 6), short=trial("short", d.survey, 5),
           detour=compare(joinpath(dir, "detour.jsonl"), old, new))
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/guide_gridworld_exploration.jl [--html | --json]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    report = evaluate()
    if args == ["--json"]
        return println(io, JSON3.write(report))
    elseif args == ["--html"]
        template = read(joinpath(@__DIR__, "gridworld_guidance.html"), String)
        return print(io, replace(template, "__GUIDANCE_DATA__" => replace(JSON3.write(report), "<" => "\\u003c")))
    end
    for (name, r) in pairs(report)
        println(io, name, " budget=", r.max_actions, " views=", length(r.views),
                " cold=", r.cold.status, "/", r.cold.verified_outcomes,
                " guided=", r.guided.status, "/", r.guided.verified_outcomes)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldGuidance.main(ARGS)
end
