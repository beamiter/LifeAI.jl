# Compare on identical observations. No search has access to the simulator.
module GridWorldSearchBenchmark
using LifeAI, Statistics

function example(n)
    spec = GridWorldSpec(; id="square", width=n, height=n, start=(1,1),
                         goal=(n,n), max_actions=2n-2)
    initial = observe_agent_environment(GridWorldEnvironment(spec))
    return GridWorldExplorer(initial; spec_sha256=spec.sha256, known_size=(n,n))
end

function measure(f, explorer)
    f(explorer)
    trials = [@timed f(explorer) for _ in 1:11]
    return (; microseconds=round(1e6 * median(t.time for t in trials); digits=2),
            bytes=Int(median(t.bytes for t in trials)))
end

function main()
    println((; julia=VERSION, cpu=Sys.CPU_NAME, threads=Threads.nthreads()))
    for n in (8, 32, 128, 256)
        explorer = example(n)
        for f in (plan_gridworld_detour, plan_gridworld_tradeoff, gridworld_route_profile)
            println((; n, planner=nameof(f), measure(f, explorer)...))
        end
    end
end
end

if abspath(PROGRAM_FILE) == @__FILE__
    GridWorldSearchBenchmark.main()
end
