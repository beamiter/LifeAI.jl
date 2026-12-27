#!/usr/bin/env julia
module GridWorldRetries
using LifeAI, JSON3

function examples()
    cross(id, walls) = GridWorldSpec(; id, width=5, height=3, start=(1, 2), goal=(5, 2),
                                       max_actions=6, walls)
    fork = [(2, 1), (2, 2), (4, 2)]
    return [
        cross("fork", fork),
        cross("closed", vcat(fork, [(2, 3)])),
        cross("budget", [(4, 2), (1, 3), (4, 1), (2, 2)]),
        GridWorldSpec(; id="fourth", width=4, height=4, start=(1, 1), goal=(4, 4),
                      max_actions=6, walls=[(2, 3), (3, 3), (4, 2)]),
    ]
end

function describe(spec)
    run = run_gridworld_retries(spec; max_attempts=4)
    cold = run_gridworld_navigation(spec)
    first(run.attempts).transitions == cold.transitions || error("cold run differs")
    attempts = map(enumerate(run.attempts)) do (i, a)
        # Each limit is an actual run. No future views may affect a prefix.
        prefix = i == length(run.attempts) ? run : run_gridworld_retries(spec; max_attempts=i)
        length(prefix.attempts) == i && last(prefix.attempts).frames == a.frames ||
            error("attempt changed at a different retry limit")
        next = prefix.restart_plan
        frames = map(a.frames) do f
            direction = isnothing(f.action) ? nothing : f.action.value
            (; f.position, f.remaining_actions, f.lower_bound, f.status, direction, f.frontier, f.view_index)
        end
        (; a.status, a.prior_views, a.verified_outcomes, frames, stop=prefix.status,
           restart_bound=isnothing(next) ? nothing : next.lower_bound)
    end
    # Only observations, never the wall list or a hidden-state digest.
    return (; spec.id, spec.start, spec.goal, spec.width, spec.height, spec.max_actions,
            run.status, run.verified_outcomes, run.views, attempts)
end

evaluate() = map(describe, examples())

function main(args; io=stdout)
    usage = "julia --project=. scripts/retry_gridworld.jl [--json | --html]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    isempty(args) || args in (["--json"], ["--html"]) || throw(ArgumentError(usage))
    report = evaluate()
    if args == ["--json"]
        return println(io, JSON3.write(report))
    elseif args == ["--html"]
        template = read(joinpath(@__DIR__, "gridworld_retries.html"), String)
        data = replace(JSON3.write(report), "<" => "\\u003c")
        return print(io, replace(template, "__RETRY_DATA__" => data))
    end
    for r in report
        moves = join((a.verified_outcomes for a in r.attempts), "+")
        println(io, r.id, " ", r.status, " moves=", moves, " total=", r.verified_outcomes)
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldRetries.main(ARGS)
end
