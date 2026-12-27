#!/usr/bin/env julia
module GridWorldInterior
using LifeAI, JSON3
include("compare_gridworld_bounds.jl")
include(joinpath(@__DIR__, "..", "benchmarks", "gridworld_interior.jl"))
const CASES = ((2290820,1086), (2290820,1361), (2310818,1411),
               (2310818,1029), (2310818,1682), (2310819,1201))

function sample(seed, number)
    n = seed == 2290820 ? 8 : 10
    batch, row = divrem(number-1, 1000)
    walls = GridWorldInteriorBenchmark.layouts(seed, n, 1000)[batch+1][row+1]
    return GridWorldSpec(; id="sample$number", width=n, height=n,
                         start=(1,1), goal=(8,8), max_actions=18, walls)
end

function evaluate()
    describe = GridWorldBounds.GridWorldScout.describe
    return map(CASES) do (seed, number)
        spec = sample(seed, number)
        runs = map((:switch, :tradeoff)) do policy
            baseline = describe(spec, policy, 18; details=true)
            preferred = describe(spec, policy, 18; details=true, prefer_interior=true)
            (; policy, baseline, preferred)
        end
        (; seed, number, runs)
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/compare_gridworld_interior.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    rows = evaluate()
    args == ["--json"] && return println(io, JSON3.write(rows))
    args == ["--html"] && return GridWorldBounds.render(io, rows)
    for row in rows, pair in row.runs
        a, b = pair.baseline, pair.preferred
        println(io, row.seed, "/", row.number, " ", pair.policy,
                " baseline=", a.status, "/", a.total, " preferred=", b.status, "/", b.total)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldInterior.main(ARGS)
end
