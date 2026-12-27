#!/usr/bin/env julia
module GridWorldBounds
using LifeAI, JSON3
include("compare_gridworld_scout.jl")
const CASES = ((2290820,1086), (2290820,35), (2290820,2371),
               (2290821,1497), (2300819,1419), (2300819,2833))

function evaluate()
    return map(CASES) do (seed, number)
        spec = GridWorldScout.sample(seed, number)
        runs = map((:switch, :tradeoff)) do policy
            hidden = GridWorldScout.describe(spec, policy, 18; details=true)
            public_size = GridWorldScout.describe(spec, policy, 18; known_size=(8,8), details=true)
            (; policy, hidden, public_size)
        end
        (; seed, number, runs)
    end
end

function render(io, rows)
    template = read(joinpath(@__DIR__, "gridworld_bounds.html"), String)
    return print(io, replace(template, "__BOUNDS_DATA__" => replace(JSON3.write(rows), "<" => "\\u003c")))
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/compare_gridworld_bounds.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    rows = evaluate()
    if args == ["--json"]
        return println(io, JSON3.write(rows))
    elseif args == ["--html"]
        return render(io, rows)
    end
    for row in rows, pair in row.runs
        a, b = pair.hidden, pair.public_size
        println(io, row.seed, "/", row.number, " ", pair.policy,
                " hidden=", a.status, "/", a.total, " public=", b.status, "/", b.total)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldBounds.main(ARGS)
end
