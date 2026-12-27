# Evaluate each policy on exactly the same survey and target, before using
# the full-map oracle to check feasibility and the bounds at each step.
module GridWorldLookaheadBenchmark
using LifeAI
include(joinpath(@__DIR__, "..", "scripts", "transfer_gridworld_routes.jl"))
include("gridworld_exploration.jl")

const ENDPOINTS = (
    ((1, 1), (3, 3), (1, 2), (5, 2)),
    ((1, 3), (5, 1), (1, 1), (5, 3)),
    ((1, 1), (5, 3), (2, 1), (4, 3)),
)

function compare(grid, start, goal, budget, source)
    target = GridWorldSpec(; grid..., id="next", start, goal, max_actions=budget)
    if isnothing(source)
        # Isolate the effect of changing only the policy with prior evidence.
        baseline = proposed = run_gridworld_navigation(target)
    else
        (; context, store, source_specs) = source
        baseline = run_gridworld_guided_exploration(target, context; store, source_specs)
        proposed = run_gridworld_guided_exploration(target, context; store, source_specs,
                                                   strategy=:lookahead)
        @assert baseline.views == proposed.views
    end
    distances = GridWorldExplorationBenchmark.distances(target)
    reachable = haskey(distances, start)
    feasible = reachable && distances[start] <= budget
    for run in (baseline, proposed)
        @assert run.verified_outcomes == length(run.path) - 1 <= budget
        @assert !run.success || (feasible && distances[start] <= run.verified_outcomes)
    end
    if !isnothing(source)
        for (i, frame) in enumerate(proposed.frames)
            pos = proposed.path[i]
            @assert pos == frame.position
            if reachable
                @assert abs(pos[1] - goal[1]) + abs(pos[2] - goal[2]) <=
                        frame.lower_bound <= distances[pos]
            end
            if frame.status === :ready
                @assert frame.lower_bound <= frame.chosen.projected_steps <= frame.remaining_actions
                @assert proposed.transitions[i].action == frame.action
            end
        end
    end
    return (; reachable, feasible, old=baseline.success, new=proposed.success,
            before=baseline.verified_outcomes, after=proposed.verified_outcomes)
end

function sweep(fixed=first(ENDPOINTS); budgets=(6, 8, 64))
    from, to, start, goal = fixed
    cells = [(x, y) for x in 1:5 for y in 1:3 if (x, y) ∉ fixed]
    rows = [NamedTuple[] for _ in budgets]
    with_source = 0
    mktempdir() do dir
        for mask in 0:(2^length(cells) - 1)
            walls = [p for (i, p) in enumerate(cells) if !iszero(mask & (1 << (i - 1)))]
            grid = (; width=5, height=3, walls)
            old = GridWorldSpec(; grid..., id="survey", start=from, goal=to, max_actions=64)
            path = joinpath(dir, "$mask.jsonl")
            learned = GridWorldTransfer.learn(path, [old])
            source = if !isempty(learned)
                with_source += 1
                id = only(learned).memory_id
                store = load_agent_memory_store(path)
                context = select_agent_memory_context(store, "survey", [id])
                (; store, context, source_specs=Dict(id => old))
            end
            for (group, budget) in zip(rows, budgets)
                push!(group, compare(grid, start, goal, budget, source))
            end
        end
    end
    return map(rows, collect(budgets)) do group, budget
        both = filter(r -> r.old && r.new, group)
        (; fixed, with_source, budget, total=length(group),
           reachable=count(r -> r.reachable, group), feasible=count(r -> r.feasible, group),
           old=count(r -> r.old, group), new=count(r -> r.new, group),
           gained=count(r -> !r.old && r.new, group), lost=count(r -> r.old && !r.new, group),
           both=length(both), shorter=count(r -> r.after < r.before, both),
           longer=count(r -> r.after > r.before, both),
           before=sum((r.before for r in both); init=0), after=sum((r.after for r in both); init=0))
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    for fixed in GridWorldLookaheadBenchmark.ENDPOINTS
        foreach(println, GridWorldLookaheadBenchmark.sweep(fixed))
        flush(stdout)
    end
end
