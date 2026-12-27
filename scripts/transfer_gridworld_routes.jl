#!/usr/bin/env julia
# Collect independent explorations. Then transfer only recorded moves to
# different tasks on the same static grid, in a fresh simulator per plan.
module GridWorldTransfer
using LifeAI, JSON3
include("explore_gridworld.jl")
const Demo = GridWorldExploration

function learn(path, specs)
    store = load_agent_memory_store(path; create=true)
    sources = NamedTuple[]
    for spec in specs
        policy = ActionSafetyPolicy(; max_idempotency_entries=spec.max_actions)
        adapter = SafeEnvironmentAdapter(GridWorldEnvironment(spec); policy)
        trial = Demo.explore(adapter)
        receipt = append_agent_environment_events!(store, adapter, spec;
            run_id="chapter223/$(spec.id)", policy=gridworld_exploration_memory_policy())
        receipt.admitted == (trial.status === :succeeded) || error("unexpected admission outcome")
        receipt.admitted || continue
        push!(sources, (; spec, memory_id=only(receipt.event_ids),
                        path=[f.position for f in trial.frames]))
    end
    return sources
end

function transfer(spec, store, sources; explore_on_miss=false)
    initial = observe_agent_environment(GridWorldEnvironment(spec))
    ids = [s.memory_id for s in sources]
    source_specs = Dict(s.memory_id => s.spec for s in sources)
    context = select_agent_memory_context(store, gridworld_memory_query(initial), ids)
    run = run_gridworld_navigation(spec, context; store, source_specs, explore_on_miss)
    paths = Dict(s.memory_id => s.path for s in sources)
    for (i, step) in enumerate(run.plan.steps)
        source = paths[step.memory_id]
        a, b = source[step.source_step], source[step.source_step + 1]
        from, to = step.reversed ? (b, a) : (a, b)
        run.path[i] == from && run.path[i+1] == to || error("transfer differs from source")
    end
    return (; task=spec.id, spec.start, spec.goal, spec.max_actions, run.mode, run.status,
            run.plan, run.path, run.success, run.verified_outcomes)
end

function examples()
    grid = (; width=5, height=3, walls=[(2, 2), (3, 2), (4, 2), (3, 1)])
    hub, west, east = (3, 3), (1, 2), (5, 2)
    sources = [GridWorldSpec(; grid..., id, start=hub, goal, max_actions=12)
               for (id, goal) in (("west", west), ("east", east))]
    target = GridWorldSpec(; grid..., id="cross", start=west, goal=east, max_actions=6)
    tight = GridWorldSpec(; grid..., id="tight", start=west, goal=east, max_actions=5)
    unseen = GridWorldSpec(; grid..., id="unseen", start=west, goal=(5, 1), max_actions=12)
    return (; grid, sources, target, tight, unseen)
end

function evaluate()
    data = examples()
    return mktempdir() do dir
        path = joinpath(dir, "routes.jsonl")
        learned = learn(path, data.sources)
        length(learned) == 2 || error("missing source episode")
        store = load_agent_memory_store(path)
        both = transfer(data.target, store, learned)
        left = transfer(data.target, store, learned[1:1])
        right = transfer(data.target, store, learned[2:2])
        tight = transfer(data.tight, store, learned)
        unseen = transfer(data.unseen, store, learned)
        fallback = transfer(data.unseen, store, learned; explore_on_miss=true)
        cold = Demo.explore(data.target)
        sources = [(; s.memory_id, task=s.spec.id, s.path) for s in learned]
        return (; data.grid, sources, both, left, right, tight, unseen, fallback, cold)
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/transfer_gridworld_routes.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    report = evaluate()
    if args == ["--json"]
        return println(io, JSON3.write(report))
    elseif args == ["--html"]
        template = read(joinpath(@__DIR__, "gridworld_transfer.html"), String)
        data = replace(JSON3.write(report), "<" => "\\u003c")
        return print(io, replace(template, "__TRANSFER_DATA__" => data))
    end
    for key in (:left, :right, :both, :tight, :unseen, :fallback)
        row = getproperty(report, key)
        println(io, key, " ", row.plan.status, " required=", row.plan.required_steps,
                " budget=", row.max_actions, " audited=", row.verified_outcomes, " mode=", row.mode, " outcome=", row.status)
    end
    println(io, "cold exploration: ", report.cold.status, " after ", report.cold.actions, " moves")
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldTransfer.main(ARGS)
end
