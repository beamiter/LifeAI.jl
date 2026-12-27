module Chapter231Interior
using Test, LifeAI, JSON3
const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
include(joinpath(ROOT, "scripts", "compare_gridworld_interior.jl"))
include(joinpath(ROOT, "scripts", "transfer_gridworld_routes.jl"))
const Demo = GridWorldInterior

@testset "Unseen rows can be essential and open exits grow the extent" begin
    task = GridWorldSpec(; id="around", width=4, height=3, start=(2,1), goal=(4,1),
                         walls=[(3,1),(3,2)], max_actions=6)
    for planner in (plan_gridworld_detour, plan_gridworld_tradeoff)
        env = GridWorldEnvironment(task)
        e = GridWorldExplorer(observe_agent_environment(env); spec_sha256=task.sha256)
        state = copy(e.passable)
        a, b = planner(e), planner(e; prefer_interior=true)
        @test e.passable == state
        @test !hasproperty(a, :interior) && a == planner(e; prefer_interior=false)
        @test b.status === :ready && b.lower_bound == a.lower_bound
        @test b.action == a.action && b.action.value == "south"
        @test b.interior.extent == (4,2)
        update_gridworld_explorer!(e, step_agent_environment!(env, b.action))
        next = planner(e; prefer_interior=true)
        @test next.interior.extent == (4,3)
        @test next.interior.status === :ready && next.interior.lower_bound == next.lower_bound == 5
        @test next.action.value == "south"
    end
    for strategy in (:detour, :tradeoff)
        r = run_gridworld_retries(task; strategy, prefer_interior=true)
        @test r.success && only(r.attempts).path == [(2,1),(2,2),(2,3),(3,3),(4,3),(4,2),(4,1)]
        @test !hasproperty(last(only(r.attempts).frames), :interior)
        public_run = run_gridworld_retries(task; strategy, known_size=(4,3))
        both = run_gridworld_retries(task; strategy, known_size=(4,3), prefer_interior=true)
        @test only(public_run.attempts).frames == only(both.attempts).frames
    end
    @test_throws ArgumentError run_gridworld_retries(task; prefer_interior=true)
end

@testset "Failure inside the inferred rectangle cannot prove global failure" begin
    task = GridWorldSpec(; id="barrier", width=4, height=2, start=(2,1), goal=(4,1),
                         walls=[(3,1),(3,2)], max_actions=12)
    for strategy in (:tradeoff, :detour)
        run = run_gridworld_retries(task; strategy, prefer_interior=true)
        middle = only(run.attempts).frames[2]
        @test middle.interior.extent == (4,2)
        @test middle.interior.status === :unreachable && isnothing(middle.interior.lower_bound)
        @test middle.status === :ready && middle.action.value == middle.interior.original_direction == "west"
        @test run.status === :unreachable && run.verified_outcomes == 2
        @test !hasproperty(run.restart_plan, :interior)
    end
end

@testset "Keep the full lower bound when a remembered interior detour is longer" begin
    grid = (; width=6, height=5, walls=[(3,y) for y in 2:5])
    mktempdir() do dir
        path = joinpath(dir, "memory.jsonl")
        source = GridWorldSpec(; grid..., id="strip", start=(2,2), goal=(1,5), max_actions=6)
        item = only(GridWorldTransfer.learn(path,[source]))
        store = load_agent_memory_store(path)
        context = select_agent_memory_context(store,"target",[item.memory_id])
        opts = (; store, source_specs=Dict(item.memory_id=>source), prefer_interior=true)
        task(limit) = GridWorldSpec(; grid..., id="target", start=(1,4), goal=(6,5), max_actions=limit)
        original = read(path)
        for strategy in (:tradeoff, :detour)
            unknown_cost = strategy === :tradeoff ? 0 : nothing
            trial(n) = run_gridworld_guided_exploration(task(n), context; opts..., strategy, unknown_cost)
            long = trial(12)
            f = first(long.frames)
            @test f.lower_bound == 10 && f.interior.lower_bound == 12
            @test f.interior.original_direction == "south" && f.action.value != "south"
            @test long.success && verify_safe_adapter_audit(long.audit).verified_outcomes == 12
            tight = first(trial(10).frames)
            @test tight.interior.status === :insufficient_budget && tight.interior.lower_bound == 12
            @test tight.status === :ready && tight.action.value == "south" && tight.lower_bound == 10
            short = trial(9)
            @test short.status === :insufficient_budget && short.verified_outcomes == 0
        end
        @test_throws ArgumentError run_gridworld_guided_exploration(task(12), context; opts..., strategy=:lookahead)
        @test read(path) == original
    end
end

@testset "Interior preference applies on restart and can help or hurt" begin
    task = Demo.sample(2290820,1086)
    opts = (; strategy=:tradeoff, retry_strategy=:detour, prefer_interior=true)
    one = run_gridworld_retries(task; opts..., max_attempts=1)
    many = run_gridworld_retries(task; opts...)
    @test one.restart_plan == first(many.attempts[2].frames)
    @test one.restart_plan.method === :detour && hasproperty(one.restart_plan, :interior)
    for (first_strategy, retry_strategy) in ((:detour,:frontier), (:frontier,:tradeoff))
        x = run_gridworld_retries(task; strategy=first_strategy, retry_strategy, prefer_interior=true)
        @test hasproperty(first(first(x.attempts).frames), :interior) == (first_strategy !== :frontier)
    end
    rows = Demo.evaluate()
    @test length(rows) == 6 && !occursin(r"walls|sha256|known_size", JSON3.write(rows))
    for row in rows, pair in row.runs
        @test all(f -> !hasproperty(f, :interior), pair.baseline.frames)
        for f in pair.preferred.frames
            f.method === :scout && continue
            f.status === :ready || continue
            evidence = f.interior
            @test f.direction in f.legal && f.lower_bound <= f.remaining_actions
            if evidence.status === :ready
                @test f.lower_bound <= evidence.lower_bound <= f.remaining_actions
            else
                @test f.direction == evidence.original_direction
            end
        end
    end
    a = first(rows[1].runs)
    @test a.baseline.status === :attempt_limit && a.preferred.status === :succeeded
    @test (a.baseline.total, a.preferred.total) == (28,31)
    pivot = only(f for f in a.preferred.frames if f.attempt == 3 && f.step == 4)
    @test pivot.interior.original_direction == "east" && pivot.direction == "south"
    @test only(pivot.choices).routes == 10
    @test all(p -> p.baseline.status === :succeeded && p.preferred.status === :attempt_limit, rows[3].runs)
    for n in (8,10)
        group = Demo.GridWorldInteriorBenchmark.sweep(71,n,1)
        @test length(group) == 6 && all(r -> r.new-r.old == r.gained-r.lost, group)
    end
    io = IOBuffer()
    Demo.main(["--html"]; io)
    html = String(take!(io))
    @test startswith(html,"<!doctype html>") && !occursin("__BOUNDS_DATA__",html)
    @test_throws ArgumentError Demo.main(["--bad"]; io=devnull)
end
end
