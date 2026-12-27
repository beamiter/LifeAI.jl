# Exhaust every 4×3 wall mask for a fixed start and goal. Each attempt gets an
# isolated journal. The explorer only receives local observations.
module GridWorldRevisitBenchmark
include(joinpath(@__DIR__, "..", "scripts", "revisit_gridworld.jl"))
include("gridworld_exploration.jl")
using LifeAI
const R = GridWorldRevisits

function sweep()
    start, goal = (1, 2), (4, 2)
    cells = [(x, y) for x in 1:4 for y in 1:3 if (x, y) != start && (x, y) != goal]
    admitted = rejected = improved = initial = revisited = optimal = shortest = 0
    mktempdir() do dir
        for mask in 0:1023
            walls = [p for (i, p) in enumerate(cells) if !iszero(mask & (1 << (i - 1)))]
            spec = GridWorldSpec(; id="trial", width=4, height=3, start, goal, walls, max_actions=64)
            path = joinpath(dir, "$mask.jsonl")
            store = load_agent_memory_store(path; create=true)
            (; result, written) = R.learn!(store, spec)
            oracle = GridWorldExplorationBenchmark.distances(spec)
            @assert haskey(oracle, start) == written.admitted
            if !written.admitted
                @assert result.status === :unreachable
                @assert isempty(store.records) && !ispath(path)
                rejected += 1
                continue
            end
            fresh = load_agent_memory_store(path)
            @assert length(fresh.records) == 1
            row = R.revisit(fresh, spec)
            @assert row.first_actions == [f.direction for f in result.frames[1:end-1]]
            @assert row.memory_id == only(written.appended_ids)
            @assert agent_memory_fingerprint(fresh) == written.store_after_sha256
            best = oracle[start]
            @assert best <= row.verified_outcomes <= result.actions
            admitted += 1
            initial += result.actions
            revisited += row.verified_outcomes
            improved += row.saved > 0
            optimal += row.verified_outcomes == best
            shortest += best
        end
    end
    return (; total=admitted + rejected, admitted, rejected, improved, initial, revisited,
            saved=initial - revisited, optimal, shortest)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(GridWorldRevisitBenchmark.sweep())
end
