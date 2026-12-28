#!/usr/bin/env julia
module GridWorldProfiles
using LifeAI, JSON3

# Only the simulator receives the hidden wall lists. The display gets a
# replay of the observations and profile, never the complete map.
function examples()
    task(id, start, goal, walls, max_actions) =
        GridWorldSpec(; id, width=7, height=7, start, goal, walls, max_actions)
    return (
        task("crossing", (1,4), (7,4), [(4,4)], 10),
        task("fork", (1,1), (7,7), [(3,1),(2,3),(3,5),(5,4),(6,5)], 16),
        task("corridor", (1,4), (7,4), [(4,3),(4,4),(4,5)], 16),
        task("budget", (1,4), (7,4), [(4,4)], 6),
        task("isolated", (2,2), (6,6), [(1,2),(2,1),(3,2),(2,3)], 12),
    )
end

function describe(spec)
    env = GridWorldEnvironment(spec)
    initial = observe_agent_environment(env)
    explorer = GridWorldExplorer(initial; spec_sha256=spec.sha256, known_size=(spec.width,spec.height))
    frames = NamedTuple[]
    while true
        p = gridworld_route_profile(explorer)
        p.status === :search_limit && throw(ArgumentError("route profile exceeds the search area limit"))
        plan = plan_gridworld_detour(explorer)
        @assert p.status == plan.status && p.lower_bound == plan.lower_bound
        known = sort!([cell for (cell, open) in explorer.passable if open])
        blocked = sort!([cell for (cell, open) in explorer.passable if !open &&
                         1 <= cell[1] <= spec.width && 1 <= cell[2] <= spec.height])
        direction = isnothing(plan.action) ? nothing : plan.action.value
        push!(frames, (; p.position, p.remaining_actions, p.status, p.lower_bound,
                         p.routes, p.layers, p.mandatory, known, blocked, direction))
        isnothing(plan.action) && break
        update_gridworld_explorer!(explorer, step_agent_environment!(env, plan.action))
    end
    return (; spec.id, spec.start, spec.goal, spec.width, spec.height, frames)
end

function render(io, rows)
    template = read(joinpath(@__DIR__, "gridworld_route_profile.html"), String)
    data = replace(JSON3.write(rows), "<" => "\\u003c")
    return print(io, replace(template, "__PROFILE_DATA__" => data))
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/gridworld_route_profile.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    rows = map(describe, examples())
    args == ["--json"] && return println(io, JSON3.write(rows))
    args == ["--html"] && return render(io, rows)
    for row in rows, (step, f) in enumerate(row.frames)
        println(io, row.id, " step=", step-1, " status=", f.status, " distance=", f.lower_bound,
                " routes=", f.routes, " required=", length(f.mandatory), " move=", f.direction)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldProfiles.main(ARGS)
end
