#!/usr/bin/env julia
module GridWorldScout
using LifeAI, JSON3
include(joinpath(@__DIR__, "..", "benchmarks", "gridworld_tradeoff.jl"))

const CASES = ((2280818,2442), (2280818,1631), (2290818,2160), (2270818,164), (2270818,538), (2290820,1086))
const CAPS = (0, 1, 2, 3, 4, 18)

function sample(seed, number)
    count = seed == 2270818 ? 500 : 1000
    batch, row = divrem(number-1, count)
    walls = GridWorldTradeoffBenchmark.layouts(seed, count)[batch+1][row+1]
    return GridWorldSpec(; id="sample$number", width=8, height=8, start=(1,1), goal=(8,8),
                         max_actions=18, walls)
end

function describe(spec, policy, cap; known_size=nothing, details=false, prefer_interior=false)
    strategy = policy === :switch ? :tradeoff : policy
    retry_strategy = policy === :switch ? :detour : policy
    r = run_gridworld_retries(spec; strategy, retry_strategy, scout_steps=cap, known_size, prefer_interior)
    initial = observe_agent_environment(GridWorldEnvironment(spec))
    frames = NamedTuple[]
    for (attempt, a) in enumerate(r.attempts)
        for (i, f) in enumerate(a.frames)
            obs = i == 1 ? initial : a.transitions[i-1].observation
            obs.state_sha256 == f.state_sha256 || error("replay frame mismatch")
            legal = obs.terminal ? nothing : String.(JSON3.read(obs.rendered).legal_actions)
            direction = isnothing(f.action) ? nothing : f.action.value
            scores = details ? (; choices=get(f, :choices, nothing), chosen=get(f, :chosen, nothing)) : (;)
            region = prefer_interior ? (; interior=get(f, :interior, nothing)) : (;)
            push!(frames, (; attempt, step=i-1, f.position, f.remaining_actions, f.lower_bound,
                            f.status, direction, f.method, scout=get(f, :scout, nothing), legal, scores..., region...))
        end
    end
    total = count(f -> !isnothing(f.direction), frames)
    total == r.verified_outcomes || error("replay action count mismatch")
    return (; policy, cap, r.status, total, frames)
end

function evaluate()
    return map(CASES) do (seed,number)
        spec = sample(seed, number)
        runs = [describe(spec, policy, cap) for policy in (:detour,:tradeoff,:switch) for cap in CAPS]
        (; seed, number, runs)
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/compare_gridworld_scout.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    rows = evaluate()
    if args == ["--json"]
        return println(io, JSON3.write(rows))
    elseif args == ["--html"]
        template = read(joinpath(@__DIR__, "gridworld_scout.html"), String)
        return print(io, replace(template, "__SCOUT_DATA__" => replace(JSON3.write(rows), "<" => "\\u003c")))
    end
    for row in rows, r in row.runs
        r.cap in (0,18) || continue
        probes = count(f -> !isnothing(f.scout), r.frames)
        println(io, row.seed, "/", row.number, " ", r.policy, " cap=", r.cap,
                " ", r.status, " moves=", r.total, " scouting=", probes)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldScout.main(ARGS)
end
