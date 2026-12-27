#!/usr/bin/env julia
module GridWorldLookahead
using LifeAI, JSON3
include("transfer_gridworld_routes.jl")
const Transfer = GridWorldTransfer

function examples(blocked, budget)
    walls = [(2, 2), (4, 1), (4, 2)]
    blocked && push!(walls, (2, 3))
    grid = (; width=5, height=3, walls)
    source = GridWorldSpec(; grid..., id="survey", start=(1, 1), goal=(3, 3), max_actions=64)
    target = GridWorldSpec(; grid..., id="cross", start=(1, 2), goal=(5, 2), max_actions=budget)
    return (; source, target)
end

function trial(path, blocked, budget)
    (; source, target) = examples(blocked, budget)
    learned = only(Transfer.learn(path, [source]))
    store = load_agent_memory_store(path)
    id = learned.memory_id
    context = select_agent_memory_context(store, "cross", [id])
    run(strategy) = run_gridworld_guided_exploration(target, context;
        store, source_specs=Dict(id => source), strategy)
    old, new = run(:frontier), run(:lookahead)
    initial = observe_agent_environment(GridWorldEnvironment(target))
    # Neither the full wall list nor a state hash that distinguishes the
    # hidden layouts is needed to explain the choices in the player.
    function describe(result)
        frames = map(eachindex(result.frames)) do i
            f = result.frames[i]
            obs = i == 1 ? initial : result.transitions[i - 1].observation
            obs.state_sha256 == f.state_sha256 || error("inconsistent frame")
            legal_actions = String.(JSON3.read(obs.rendered).legal_actions)
            direction = isnothing(f.action) ? nothing : f.action.value
            isnothing(direction) || direction in legal_actions || error("illegal step")
            base = (; f.position, f.status, f.lower_bound, f.remaining_actions,
                     direction, legal_actions)
            hasproperty(f, :chosen) ? (; base..., f.optimistic, f.chosen) : base
        end
        return (; result.status, result.verified_outcomes, frames)
    end
    views = [(; v.position, v.legal_actions, v.source_step) for v in new.views]
    return (; budget, target.start, target.goal, views, frontier=describe(old), lookahead=describe(new))
end

function evaluate()
    return mktempdir() do dir
        map((6, 8, 10)) do budget
            blocked = trial(joinpath(dir, "blocked-$budget.jsonl"), true, budget)
            open = trial(joinpath(dir, "open-$budget.jsonl"), false, budget)
            blocked.views == open.views &&
                first(blocked.frontier.frames) == first(open.frontier.frames) &&
                first(blocked.lookahead.frames) == first(open.lookahead.frames) ||
                error("a hidden wall affected the first decision")
            (; budget, blocked, open)
        end
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/compare_gridworld_lookahead.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    report = evaluate()
    if args == ["--json"]
        return println(io, JSON3.write(report))
    elseif args == ["--html"]
        template = read(joinpath(@__DIR__, "gridworld_lookahead.html"), String)
        return print(io, replace(template, "__LOOKAHEAD_DATA__" => replace(JSON3.write(report), "<" => "\\u003c")))
    end
    for pair in report, name in (:blocked, :open)
        r = getproperty(pair, name)
        println(io, name, " budget=", r.budget, " first=", first(r.lookahead.frames).direction,
                " frontier=", r.frontier.status, "/", r.frontier.verified_outcomes,
                " lookahead=", r.lookahead.status, "/", r.lookahead.verified_outcomes)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldLookahead.main(ARGS)
end
