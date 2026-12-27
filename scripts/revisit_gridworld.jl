#!/usr/bin/env julia
# Chapter 222. Learn on the first visit, then plan a second visit from a
# freshly loaded journal. The replay path has no write calls.
module GridWorldRevisits
using LifeAI, JSON3
include("explore_gridworld.jl")
const Demo = GridWorldExploration

function scenarios()
    detour = GridWorldSpec(; id="corridor", width=5, height=4, start=(1, 3), goal=(5, 3),
        walls=[(1, 1), (2, 1), (3, 1), (4, 2), (2, 3), (3, 3), (4, 3)], max_actions=16)
    return [Demo.fork(), detour, [t.spec for t in load_gridworld_tasks(Demo.FIXTURE).tasks]...]
end

run_id(spec) = "chapter222/" * spec.id

function learn!(store, spec)
    adapter = SafeEnvironmentAdapter(GridWorldEnvironment(spec))
    result = Demo.explore(adapter)
    written = append_agent_environment_events!(store, adapter, spec;
        run_id=run_id(spec), policy=gridworld_exploration_memory_policy())
    written.admitted == (result.status === :succeeded) || error("unexpected admission decision")
    return (; result, written)
end

function revisit(store, spec)
    policy = gridworld_exploration_memory_policy()
    ids = [r.id for r in store.records if
        get(r.metadata, "record_kind", "") == "environment_event" &&
        get(r.metadata, "policy", "") == String(policy.name) &&
        get(r.metadata, "run_id", "") == run_id(spec)]
    length(ids) == 1 || throw(ArgumentError("expected one exploration record for $(spec.id)"))
    adapter = SafeEnvironmentAdapter(GridWorldEnvironment(spec))
    query = gridworld_memory_query(observe_agent_environment(adapter))
    context = select_gridworld_memory_context(store, spec, query, ids)
    plan = plan_gridworld_memory_route(spec, context; store)
    plan.status === :ready && plan.state_sha256 == observe_agent_environment(adapter).state_sha256 ||
        error("revisit plan unavailable or stale")
    actions = String.(JSON3.read(only(context.hits).text).actions)
    path = [spec.start]
    for (i, step) in enumerate(plan.steps)
        t = step_agent_environment!(adapter, AgentEnvironmentAction("move", step.direction);
                                    idempotency_key="revisit-$i")
        t.accepted || error("blocked move during revisit")
        push!(path, adapter.environment.position)
    end
    stats = verify_safe_adapter_audit(safe_adapter_audit_payload(adapter))
    stats.verified_outcomes == length(plan.steps) <= length(actions) &&
        !stats.estop_active && adapter.environment.success || error("revisit failed")
    first_path = accumulate(LifeAI._gridworld_target, actions; init=spec.start)
    return (; task=spec.id, spec.width, spec.height, spec.walls, spec.start, spec.goal,
            memory_id=only(ids), first_actions=actions, first_path=[spec.start; first_path],
            revisit_steps=plan.steps, revisit_path=path, stats.verified_outcomes,
            saved=length(actions) - length(plan.steps))
end

function evaluate(path; learn=false)
    specs = scenarios()
    if learn
        store = load_agent_memory_store(path; create=true)
        for spec in specs
            learn!(store, spec).written.admitted || error("failed to learn $(spec.id)")
        end
    end
    fresh = load_agent_memory_store(path)
    results = [revisit(fresh, spec) for spec in specs]
    return (; store_sha256=agent_memory_fingerprint(fresh), total=length(results),
            improved=count(r -> r.saved > 0, results),
            first_steps=sum(r -> length(r.first_actions), results),
            revisit_steps=sum(r -> r.verified_outcomes, results), results)
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/revisit_gridworld.jl " *
            "[--learn JOURNAL | --recall JOURNAL] [--html | --json]"
    args in (["-h"], ["--help"]) && return println(io, usage,
        "\n--learn appends successful explorations. --recall reads the journal without writing.",
        "\nWith neither, use a temporary journal. Format flags come last.")
    opts = collect(String, args)
    format = !isempty(opts) && last(opts) in ("--html", "--json") ? pop!(opts) : nothing
    report = if isempty(opts)
        mktempdir(dir -> evaluate(joinpath(dir, "routes.jsonl"); learn=true))
    elseif length(opts) == 2 && first(opts) in ("--learn", "--recall") &&
           !startswith(last(opts), "--") && !isempty(strip(last(opts)))
        evaluate(last(opts); learn=first(opts) == "--learn")
    else
        throw(ArgumentError(usage))
    end
    if format == "--html"
        template = read(joinpath(@__DIR__, "gridworld_revisits.html"), String)
        data = replace(JSON3.write(report), "<" => "\\u003c")
        return print(io, replace(template, "__REVISIT_DATA__" => data))
    elseif format == "--json"
        return println(io, JSON3.write(report))
    end
    println(io, report.total, " revisits, ", report.first_steps, " → ", report.revisit_steps,
            " steps, ", report.improved, " shorter routes")
    for row in report.results
        println(io, row.task, " ", length(row.first_actions), " → ", row.verified_outcomes)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldRevisits.main(ARGS)
end
