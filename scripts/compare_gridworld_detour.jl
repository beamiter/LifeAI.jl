#!/usr/bin/env julia
module GridWorldDetour
using LifeAI, JSON3

function examples()
    task(id, walls) = GridWorldSpec(; id, width=4, height=4, start=(1, 1), goal=(4, 4),
                                     walls, max_actions=6)
    return [task("gain", [(4, 2)]), task("cost", [(2, 3), (3, 2)]),
            task("retry", [(2, 3), (3, 3), (4, 2)]), task("blocked", [(3, 4), (4, 3)])]
end

function describe(spec, strategy)
    run = run_gridworld_retries(spec; strategy)
    frames = NamedTuple[]
    total = 0
    for (attempt, a) in enumerate(run.attempts)
        for (i, f) in enumerate(a.frames)
            choices = strategy === :detour ? f.choices : nothing
            direction = isnothing(f.action) ? nothing : f.action.value
            push!(frames, (; attempt, step=i-1, total, f.position, f.remaining_actions,
                            f.lower_bound, f.status, direction, choices))
            total += !isnothing(direction)
        end
    end
    total == run.verified_outcomes || error("unverified move in replay")
    return (; run.status, run.views, frames, total)
end

function evaluate()
    rows = map(examples()) do spec
        frontier = describe(spec, :frontier)
        detour = describe(spec, :detour)
        (; spec.id, spec.width, spec.height, spec.start, spec.goal, frontier, detour)
    end
    # The two decisions up through (2, 1) have identical evidence in
    # every scenario. No map, hidden-state hash or future view is needed.
    for row in rows, policy in (:frontier, :detour)
        r, ref = getproperty(row, policy), getproperty(first(rows), policy)
        r.views[1:2] == ref.views[1:2] && r.frames[1:2] == ref.frames[1:2] ||
            error("hidden wall changed an earlier decision")
    end
    return rows
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/compare_gridworld_detour.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    report = evaluate()
    if args == ["--json"]
        return println(io, JSON3.write(report))
    elseif args == ["--html"]
        template = read(joinpath(@__DIR__, "gridworld_detour.html"), String)
        data = replace(JSON3.write(report), "<" => "\\u003c")
        return print(io, replace(template, "__DETOUR_DATA__" => data))
    end
    for r in report
        println(io, r.id, " frontier=", r.frontier.status, "/", r.frontier.total,
                " detour=", r.detour.status, "/", r.detour.total)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldDetour.main(ARGS)
end
