#!/usr/bin/env julia
# Offline replay of the recorded Chapter 42 retrieval arm. No model or embedding pass.
module GridWorldMemoryRoutes
using JSON3
using LifeAI

const ROOT = joinpath(@__DIR__, "..")
const FIXTURE = joinpath(ROOT, "test", "episodes", "episode08_environment_action_loop",
    "chapter40_deterministic_gridworld", "fixtures", "gridworld_tasks.json")
const ARCHIVE = joinpath(ROOT, "benchmark_results", "chapter42_qwen3_environment_memory")
include("gridworld_memory_report.jl")

function memory_context(spec, store, row)
    trace = row.trace
    row.experiment_schema_version === 1 && trace.schema_version === AGENT_ENVIRONMENT_TRACE_FORMAT_VERSION ||
        error("unsupported archive version for $(spec.id)")
    row.phase == "reader" && row.arm == "memory_retrieved" && trace.feedback == "none" &&
        trace.environment == "deterministic_gridworld" && trace.task == spec.id &&
        trace.spec_sha256 == spec.sha256 || error("task or arm mismatch for $(spec.id)")
    mem = trace.memory
    mem.ids isa AbstractVector && mem.scores isa AbstractVector &&
        length(mem.ids) == length(mem.scores) == 1 &&
        all(s -> s isa Real && !(s isa Bool) && isfinite(Float32(s)), mem.scores) ||
        error("invalid retrieval evidence for $(spec.id)")
    observation = observe_agent_environment(GridWorldEnvironment(spec))
    trace.initial_observation == JSON3.read(observation.rendered) &&
        trace.initial_observation_sha256 == observation.rendered_sha256 &&
        mem.query == gridworld_memory_query(observation) || error("initial observation mismatch")
    context = select_gridworld_memory_context(store, spec, mem.query, mem.ids)
    only(mem.ids) == row.expected_memory_id && context.query_sha256 == mem.query_sha256 &&
        context.rendered_sha256 == mem.context_sha256 &&
        context.store_sha256 == mem.store_sha256 == row.journal_store_sha256 ||
        error("retrieval evidence mismatch for $(spec.id)")
    return context
end

# Only the prefix available at each decision enters planning. Reconstruct
# the original environment transitions independently of the model's summary.
function checkpoints(spec, trace, context, store)
    env = GridWorldEnvironment(spec)
    points = map(0:length(trace.transitions)) do i
        if i > 0
            recorded = trace.transitions[i]
            action = AgentEnvironmentAction(recorded.action.name, recorded.action.value)
            actual = step_agent_environment!(env, action)
            payload = LifeAI._agent_environment_transition_payload(actual)
            JSON3.read(JSON3.write(payload)) == recorded ||
                error("transition mismatch for $(spec.id) at step $i")
        end
        plan = plan_gridworld_memory_route(env, context; store)
        (; after=i, position=env.position, plan.status, plan.required_steps, plan.remaining_actions)
    end
    trace.final_state_sha256 == observe_agent_environment(env).state_sha256 &&
        env.terminal === trace.terminal && env.success === trace.success ||
        error("recorded final state mismatch for $(spec.id)")
    return points
end

function evaluate_task(task, store, row, after)
    spec = task.spec
    context = memory_context(spec, store, row)
    trace = row.trace
    0 <= after <= length(trace.transitions) || throw(ArgumentError(
        "--after must be between 0 and $(length(trace.transitions)) for $(spec.id)"))
    points = checkpoints(spec, trace, context, store)
    # Dispatch the chosen counterfactual through the safety adapter on an
    # isolated in-memory grid. Never append this run to the source journal.
    env = GridWorldEnvironment(spec)
    adapter = SafeEnvironmentAdapter(env)
    function move(direction)
        action = AgentEnvironmentAction("move", direction)
        return step_agent_environment!(adapter, action; idempotency_key="move-$(env.actions + 1)")
    end
    for i in 1:after
        move(trace.transitions[i].action.value)
    end
    plan = plan_gridworld_memory_route(env, context; store)
    observe_agent_environment(adapter).state_sha256 == plan.state_sha256 || error("stale plan")
    path = [env.position]
    for step in plan.steps
        move(step.direction).accepted || error("unexpected blocked step in $(spec.id)")
        push!(path, env.position)
    end
    audit = verify_safe_adapter_audit(safe_adapter_audit_payload(adapter))
    audit.verified_outcomes == env.actions && !audit.estop_active || error("safety audit mismatch")
    env.success == (plan.status in (:ready, :succeeded)) || error("route outcome mismatch")
    first_lost = findfirst(p -> p.status in (:insufficient_budget, :exhausted), points)
    return (; task=spec.id, width=spec.width, height=spec.height, walls=spec.walls,
            start=spec.start, goal=spec.goal, max_actions=spec.max_actions,
            original_success=trace.success, original_actions=length(trace.transitions),
            original_blocked=count(t -> !t.accepted, trace.transitions),
            first_infeasible=isnothing(first_lost) ? nothing : points[first_lost].after,
            checkpoints=points, after, plan, path, success=env.success, actions=env.actions,
            verified_outcomes=audit.verified_outcomes,
            final_state_sha256=observe_agent_environment(env).state_sha256)
end

function evaluate(; task=nothing, after=0)
    after == 0 || !isnothing(task) || throw(ArgumentError("--after requires --task"))
    tasks = load_gridworld_tasks(FIXTURE).tasks
    isnothing(task) || filter!(t -> t.id == task, tasks)
    isempty(tasks) && throw(ArgumentError("unknown GridWorld task"))
    rows = Dict{String,Any}()
    for line in eachline(joinpath(ARCHIVE, "qwen3-8b_environment_memory_trace.jsonl"))
        row = JSON3.read(line)
        row.arm == "memory_retrieved" || continue
        haskey(rows, row.trace.task) && error("duplicate retrieved trace for $(row.trace.task)")
        rows[row.trace.task] = row
    end
    # A Git checkout may make this public fixture group-readable. Use a
    # private copy so the journal loader retains its normal permissions checks.
    return mktempdir() do dir
        path = joinpath(dir, "journal.jsonl")
        cp(joinpath(ARCHIVE, "environment-memory.jsonl"), path)
        chmod(path, 0o600)
        store = load_agent_memory_store(path)
        results = [evaluate_task(t, store, rows[t.id], after) for t in tasks]
        (; total=length(results), original_successes=count(r -> r.original_success, results),
           successes=count(r -> r.success, results), verified_outcomes=sum(r -> r.verified_outcomes, results),
           results)
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/replay_gridworld_memory_routes.jl " *
            "[--task grid/08 [--after 12]] [--json | --html]"
    if args in (["--help"], ["-h"])
        println(io, usage)
        return println(io, "Replay verified routes on local grids. --after N uses the simulator state " *
                           "after N recorded actions, including blocked moves.")
    end
    task = after = format = nothing
    i = 1
    while i <= length(args)
        flag = args[i]
        if flag == "--task" && isnothing(task) && i < length(args)
            i += 1
            task = args[i]
        elseif flag == "--after" && isnothing(after) && i < length(args)
            i += 1
            after = tryparse(Int, args[i])
            isnothing(after) && throw(ArgumentError(usage))
        elseif flag in ("--json", "--html") && isnothing(format)
            format = flag
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    !isnothing(after) && isnothing(task) && throw(ArgumentError("--after requires --task"))
    report = evaluate(; task, after=something(after, 0))
    format == "--json" && return println(io, JSON3.write(report))
    format == "--html" && return write_html(io, report)
    println(io, "Chapter 42 recorded retrieval $(report.original_successes)/$(report.total), " *
                "verified route replay $(report.successes)/$(report.total)")
    for r in report.results
        println(io, r.task, " after ", r.after, " actions, ", r.plan.status, ", need ",
                r.plan.required_steps, ", remaining ", r.plan.remaining_actions, ", verified ",
                r.verified_outcomes, ", route ", join((s.direction for s in r.plan.steps), " "))
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldMemoryRoutes.main(ARGS)
end
