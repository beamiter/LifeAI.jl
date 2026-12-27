# An observed bypass across the bottom row. Enumerate every combination
# of the four hidden upper cells and five middle cells.
module GridWorldSurveyBenchmark
using LifeAI, JSON3
include(joinpath(@__DIR__, "..", "scripts", "compare_gridworld_tradeoff.jl"))

function sweep()
    cells = vcat([(x,1) for x in 3:6], [(x,2) for x in 2:6])
    policies = ((; strategy=:detour), (; strategy=:tradeoff, unknown_cost=1),
                (; strategy=:tradeoff, unknown_cost=10))
    rows = map(0:511) do mask
        walls = [p for (i,p) in enumerate(cells) if !iszero(mask & (1 << (i-1)))]
        GridWorldTradeoff.survey(walls) do run, _
            results = map(p -> run(; p...), policies)
            @assert last(results).success && all(f -> f.status !== :ready ||
                f.chosen.unknown == 0, last(results).frames)
            for r in results
                @assert r.verified_outcomes == length(r.transitions) <= 10
            end
            map(r -> (; r.success, moves=r.verified_outcomes), results)
        end
    end
    return map(eachindex(policies)) do i
        (; policies[i]..., total=length(rows), success=count(r -> r[i].success, rows),
         moves=sum(r -> r[i].moves, rows),
         gained=count(r -> !r[1].success && r[i].success, rows),
         lost=count(r -> r[1].success && !r[i].success, rows))
    end
end

function main(args)
    isempty(args) || throw(ArgumentError("usage: julia --project=. benchmarks/gridworld_survey.jl"))
    foreach(r -> println(JSON3.write(r)), sweep())
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldSurveyBenchmark.main(ARGS)
end
