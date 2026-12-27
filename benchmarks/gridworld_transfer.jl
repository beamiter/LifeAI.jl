# Fixed endpoints and budgets, all 2^9 layouts of the other cells. Only
# compare against full-map distances after all three policies have terminated.
module GridWorldTransferBenchmark
include(joinpath(@__DIR__, "..", "scripts", "transfer_gridworld_routes.jl"))
include("gridworld_exploration.jl")
using LifeAI
const Transfer = GridWorldTransfer

function sweep()
    start, hub, goal = (1, 2), (2, 3), (4, 2)
    cells = [(x, y) for x in 1:4 for y in 1:3 if (x, y) ∉ (start, hub, goal)]
    total = reachable = feasible = cold_success = with_memory = 0
    no_sources = gaps = over_budget = audited = optimal = both_needed = 0
    hybrid_success = hybrid_audited = cold_only = transfer_only = overlap = 0
    mktempdir() do dir
        for mask in 0:511
            walls = [p for (i, p) in enumerate(cells) if !iszero(mask & (1 << (i - 1)))]
            grid = (; width=4, height=3, walls)
            specs = [GridWorldSpec(; grid..., id, start=hub, goal=destination, max_actions=64)
                     for (id, destination) in (("west", start), ("east", goal))]
            target = GridWorldSpec(; grid..., id="cross", start, goal, max_actions=5)
            path = joinpath(dir, "$mask.jsonl")
            sources = Transfer.learn(path, specs)
            cold = Transfer.Demo.explore(target)
            success = false
            if isempty(sources)
                @assert !ispath(path)
                no_sources += 1
                hybrid = run_gridworld_navigation(target)
            else
                store = load_agent_memory_store(path)
                result = Transfer.transfer(target, store, sources)
                hybrid = Transfer.transfer(target, store, sources; explore_on_miss=true)
                success = result.success
                audited += result.verified_outcomes
                gaps += result.plan.status === :no_known_route
                over_budget += result.plan.status === :insufficient_budget
                if success && length(sources) == 2
                    # A plan citing two IDs need not require both records.
                    # Remove each in turn and actually measure coverage.
                    singles = [Transfer.transfer(target, store, [s]) for s in sources]
                    both_needed += all(r -> !r.success, singles)
                end
            end
            distances = GridWorldExplorationBenchmark.distances(target)
            available = haskey(distances, start)
            fits = available && distances[start] <= target.max_actions
            cold_ok = cold.status === :succeeded
            @assert !(success || cold_ok || hybrid.success) || fits
            @assert hybrid.success == (success || (hybrid.mode === :explore && cold_ok))
            hybrid_success += hybrid.success
            hybrid_audited += hybrid.verified_outcomes
            if success
                @assert distances[start] <= result.verified_outcomes <= target.max_actions
                optimal += result.verified_outcomes == distances[start]
            end
            total += 1
            reachable += available
            feasible += fits
            cold_success += cold_ok
            with_memory += success
            cold_only += cold_ok && !success
            transfer_only += success && !cold_ok
            overlap += cold_ok && success
        end
    end
    @assert no_sources + gaps + over_budget + with_memory == total
    @assert cold_success == cold_only + overlap && with_memory == transfer_only + overlap
    return (; total, reachable, feasible, cold_success, with_memory, both_needed, optimal,
            no_sources, gaps, over_budget, cold_only, transfer_only, overlap, audited, hybrid_success, hybrid_audited)
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    println(GridWorldTransferBenchmark.sweep())
end
