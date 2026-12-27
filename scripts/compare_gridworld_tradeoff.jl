#!/usr/bin/env julia
module GridWorldTradeoff
using LifeAI, JSON3
include("transfer_gridworld_routes.jl")

# Two walks in opposite directions reveal the exits of every bottom cell.
# They do not reveal the upper corridor. Reopen the journal before transfer.
function survey(f, walls; budget=10)
    grid = (; width=7, height=3, walls)
    specs = [GridWorldSpec(; grid..., id, start, goal, max_actions=6)
             for (id, start, goal) in (("east", (1,3), (7,3)), ("west", (7,3), (1,3)))]
    target = GridWorldSpec(; grid..., id="cross", start=(1,1), goal=(7,1), max_actions=budget)
    return mktempdir() do dir
        path = joinpath(dir, "survey.jsonl")
        sources = GridWorldTransfer.learn(path, specs)
        length(sources) == 2 || error("incomplete survey")
        store = load_agent_memory_store(path)
        context = select_agent_memory_context(store, "cross", [s.memory_id for s in sources])
        source_specs = Dict(s.memory_id => s.spec for s in sources)
        run(; kwargs...) = run_gridworld_guided_exploration(target, context; store, source_specs, kwargs...)
        return f(run, target)
    end
end

function describe(run, initial)
    frames = NamedTuple[]
    attempts = hasproperty(run, :attempts) ? run.attempts : (run,)
    for (attempt, a) in enumerate(attempts)
        for (i, f) in enumerate(a.frames)
            direction = isnothing(f.action) ? nothing : f.action.value
            options = get(f, :options, nothing)
            chosen = get(f, :chosen, nothing)
            # Record only the observed exits. Terminal observations reveal none.
            obs = i == 1 ? initial : a.transitions[i-1].observation
            obs.state_sha256 == f.state_sha256 || error("wrong replay frame")
            legal = obs.terminal ? nothing : String.(JSON3.read(obs.rendered).legal_actions)
            push!(frames, (; attempt, step=i-1, f.position, f.remaining_actions, f.lower_bound,
                            f.status, direction, legal, options, chosen))
        end
    end
    total = count(f -> !isnothing(f.direction), frames)
    total == run.verified_outcomes || error("unverified move in replay")
    return (; run.status, total, frames)
end

function compare(run, spec)
    initial = observe_agent_environment(GridWorldEnvironment(spec))
    detour = describe(run(; strategy=:detour), initial)
    tradeoff = [describe(run(; strategy=:tradeoff, unknown_cost=k), initial) for k in 0:4]
    return (; detour, tradeoff)
end

function corridor(blocked)
    walls = [(x,2) for x in 2:6]
    blocked && push!(walls, (4,1))
    return survey(walls) do run, spec
        views = [(; v.position, legal=v.legal_actions) for v in run(; strategy=:detour).views]
        (; id=blocked ? "wall" : "open", width=7, height=3, goal=(7,1), views, compare(run, spec)...)
    end
end

function retry(id, layout)
    walls = [((i-1)%8+1, (i-1)÷8+1) for (i,c) in enumerate(layout) if c == '#']
    spec = GridWorldSpec(; id, width=8, height=8, start=(1,1), goal=(8,8), walls, max_actions=18)
    run(; kwargs...) = run_gridworld_retries(spec; kwargs...)
    return (; spec.id, spec.width, spec.height, spec.goal, views=[], compare(run, spec)...)
end

function evaluate()
    wall, open = corridor(true), corridor(false)
    wall.views == open.views || error("corridors have different survey evidence")
    # 2270818, map 558 and 2280818, map 1631 in the two benchmark sets.
    gain = retry("gain", ".......#..##..#....#..........#..#...#....###..#.#...#...#.#..#.")
    loss = retry("loss", "......###......#.........#...#....#.#.##.###.#.........##....#..")
    return [wall, open, gain, loss]
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/compare_gridworld_tradeoff.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    rows = evaluate()
    if args == ["--json"]
        return println(io, JSON3.write(rows))
    elseif args == ["--html"]
        template = read(joinpath(@__DIR__, "gridworld_tradeoff.html"), String)
        return print(io, replace(template, "__TRADEOFF_DATA__" => replace(JSON3.write(rows), "<" => "\\u003c")))
    end
    for r in rows
        showrun(a) = string(a.status, "/", a.total)
        println(io, r.id, " detour=", showrun(r.detour),
                " cost[0:4]=", join(showrun.(r.tradeoff), ", "))
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldTradeoff.main(ARGS)
end
