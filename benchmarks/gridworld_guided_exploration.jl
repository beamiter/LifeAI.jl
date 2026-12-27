# Keep all four endpoints fixed. Compare the same target with and without
# historic observations. Score both policies only after they have finished.
module GridWorldGuidedBenchmark
using LifeAI
include(joinpath(@__DIR__, "..", "scripts", "transfer_gridworld_routes.jl"))
include("gridworld_exploration.jl")
const Transfer = GridWorldTransfer

function trial(path, walls, width, budget)
    grid = (; width, height=3, walls)
    source = GridWorldSpec(; grid..., id="survey", start=(1, 1), goal=(3, 3), max_actions=64)
    target = GridWorldSpec(; grid..., id="cross", start=(1, 2), goal=(width, 2), max_actions=budget)
    learned = Transfer.learn(path, [source])
    cold = run_gridworld_navigation(target)
    if isempty(learned)
        @assert !ispath(path)
        guided = cold
        route = :no_source
    else
        store = load_agent_memory_store(path)
        id = only(learned).memory_id
        context = select_agent_memory_context(store, "survey", [id])
        opts = (; store, source_specs=Dict(id => source))
        route = plan_gridworld_transfer(target, context; opts...).status
        guided = run_gridworld_guided_exploration(target, context; opts...)
        @assert length(guided.path) == length(guided.frames) == guided.verified_outcomes + 1
    end
    distances = GridWorldExplorationBenchmark.distances(target)
    distance = get(distances, target.start, nothing)
    feasible = !isnothing(distance) && distance <= budget
    for result in (cold, guided)
        @assert result.verified_outcomes <= budget
        @assert !result.success || (feasible && result.verified_outcomes >= distance)
    end
    if route !== :no_source
        for (pos, f) in zip(guided.path, guided.frames)
            @assert f.position == pos
            if haskey(distances, pos)
                @assert abs(pos[1] - target.goal[1]) + abs(pos[2] - target.goal[2]) <=
                        f.lower_bound <= distances[pos]
            end
        end
    end
    return (; route, feasible, reachable=!isnothing(distance), cold=cold.success,
            guided=guided.success, before=cold.verified_outcomes, after=guided.verified_outcomes)
end

function sweep(; width=5, budget=width + 1)
    width in (4, 5) || throw(ArgumentError("expected width 4 or 5"))
    fixed = ((1, 1), (3, 3), (1, 2), (width, 2))
    cells = [(x, y) for x in 1:width for y in 1:3 if (x, y) ∉ fixed]
    rows = mktempdir() do dir
        map(0:(2^length(cells) - 1)) do mask
            walls = [p for (i, p) in enumerate(cells) if !iszero(mask & (1 << (i - 1)))]
            trial(joinpath(dir, "$mask.jsonl"), walls, width, budget)
        end
    end
    function summarize(group)
        both = filter(r -> r.cold && r.guided, group)
        return (; total=length(group), reachable=count(r -> r.reachable, group),
                feasible=count(r -> r.feasible, group), cold=count(r -> r.cold, group),
                guided=count(r -> r.guided, group), gained=count(r -> !r.cold && r.guided, group),
                lost=count(r -> r.cold && !r.guided, group), both=length(both),
                shorter=count(r -> r.after < r.before, both),
                longer=count(r -> r.after > r.before, both),
                before=sum((r.before for r in both); init=0),
                after=sum((r.after for r in both); init=0))
    end
    return (; width, budget, all=summarize(rows),
            no_source=count(r -> r.route === :no_source, rows),
            missing_route=summarize(filter(r -> r.route === :no_known_route, rows)),
            over_budget=count(r -> r.route === :insufficient_budget, rows),
            ready=count(r -> r.route === :ready, rows))
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(GridWorldGuidedBenchmark.sweep())
    println(GridWorldGuidedBenchmark.sweep(; budget=64))
end
