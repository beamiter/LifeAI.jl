module Chapter230Bounds
using Test, LifeAI, JSON3
const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
include(joinpath(ROOT, "scripts", "compare_gridworld_bounds.jl"))
include(joinpath(ROOT, "scripts", "transfer_gridworld_routes.jl"))
include(joinpath(ROOT, "benchmarks", "gridworld_bounds.jl"))
const Demo = GridWorldBounds
const barrier = (; width=4, height=2, walls=[(3,1),(3,2)], max_actions=12)
const task = GridWorldSpec(; barrier..., id="barrier", start=(2,1), goal=(4,1))

@testset "A public edge can close an optimistic detour" begin
    for plan in (plan_gridworld_detour, plan_gridworld_tradeoff, plan_gridworld_lookahead)
        env = GridWorldEnvironment(task)
        obs = observe_agent_environment(env)
        unbounded = GridWorldExplorer(obs; spec_sha256=task.sha256)
        bounded = GridWorldExplorer(obs; spec_sha256=task.sha256, known_size=(Int8(4),UInt8(2)))
        @test isnothing(unbounded.known_size) && bounded.known_size === (4,2)
        @test bounded.passable == unbounded.passable
        @test plan(bounded).action.value == "south"
        move = step_agent_environment!(env, plan(bounded).action)
        update_gridworld_explorer!(unbounded, move)
        update_gridworld_explorer!(bounded, move)
        @test unbounded.passable == bounded.passable
        @test plan(unbounded).status === :ready
        @test plan(bounded).status === :unreachable
        @test isnothing(plan(bounded).action) && isnothing(plan(bounded).lower_bound)
    end
    for strategy in (:tradeoff, :detour)
        limited = run_gridworld_retries(task; strategy, known_size=(4,2), scout_steps=10)
        @test limited.status === limited.restart_plan.status === :unreachable
        @test limited.verified_outcomes == 1
        @test only(limited.attempts).path == [(2,1),(2,2)]
        hidden = run_gridworld_retries(task; strategy, max_attempts=1)
        @test hidden.status === :unreachable && hidden.verified_outcomes == 2
        @test only(hidden.attempts).path == [(2,1),(2,2),(1,2)]
    end
end

@testset "Trusted dimensions fail before a contradictory observation is merged" begin
    env = GridWorldEnvironment(GridWorldSpec(; id="open", width=3, height=3, start=(1,1),
                                             goal=(3,1), max_actions=5))
    initial = observe_agent_environment(env)
    explore(size) = GridWorldExplorer(initial; spec_sha256=env.spec.sha256, known_size=size)
    for value in ((1,), [3,3], (3,2,1), (true,3), (3,2.0), (big(typemax(Int))+1,2),
                  (0,3), (2,3), (3,1))
        @test_throws ArgumentError explore(value)
        @test_throws ArgumentError run_gridworld_retries(task; known_size=value)
    end
    @test_throws ArgumentError run_gridworld_retries(task; known_size=(5,2))
    e = explore((3,2))
    original = copy(e.passable)
    step = step_agent_environment!(env, AgentEnvironmentAction("move", "south"))
    @test_throws ArgumentError update_gridworld_explorer!(e, step)
    @test e.passable == original && e.visited == Set([(1,1)])
    @test e.position == (1,1) && e.observation === initial && e.remaining == 5
    huge = explore((typemax(Int),typemax(Int)))
    @test huge.passable == original
    @test plan_gridworld_detour(huge) == plan_gridworld_detour(explore(nothing))
end

@testset "Only public dimensions and journal evidence can close the starting route" begin
    mktempdir() do dir
        survey = GridWorldSpec(; barrier..., id="survey", start=(2,2), goal=(2,1))
        path = joinpath(dir, "views.jsonl")
        id = only(GridWorldTransfer.learn(path, [survey])).memory_id
        store = load_agent_memory_store(path)
        context = select_agent_memory_context(store, "again", [id])
        opts = (; store, source_specs=Dict(id=>survey))
        saved = read(path)
        for strategy in (:detour, :tradeoff, :lookahead)
            result = run_gridworld_guided_exploration(task, context; opts..., strategy, known_size=(4,2))
            @test result.status === :unreachable && result.verified_outcomes == 0
            @test only(result.frames).visited_cells == 1
            @test verify_safe_adapter_audit(result.audit).verified_outcomes == 0
            blind = run_gridworld_guided_exploration(task, context; opts..., strategy)
            @test first(blind.frames).status === :ready && result.views == blind.views
        end
        @test_throws ArgumentError run_gridworld_guided_exploration(task, context; opts..., known_size=(5,2))
        @test saved == read(path)
    end
end

@testset "Paired comparisons preserve budgets and expose both kinds of result" begin
    rows = Demo.evaluate()
    @test length(rows) == 6 && !occursin(r"walls|sha256", JSON3.write(rows))
    for row in rows, pair in row.runs, run in (pair.hidden,pair.public_size)
        @test run.total == count(f -> !isnothing(f.direction), run.frames)
        @test all(f -> isnothing(f.direction) || (f.direction in f.legal && f.step < 18), run.frames)
        @test all(f -> f.attempt <= 3 && f.remaining_actions == 18-f.step, run.frames)
        if run === pair.public_size
            @test all(f -> isnothing(f.scout) ||
                all(p -> all(x -> 1 <= x <= 8, p.cell), f.scout.probes), run.frames)
        end
    end
    mixed = [r.runs[1] for r in rows]
    @test mixed[1].hidden.status === :attempt_limit && mixed[1].public_size.status === :succeeded
    divergence(run) = only(f for f in run.frames if f.attempt == 3 && f.step == 4)
    a, b = divergence(mixed[1].hidden), divergence(mixed[1].public_size)
    @test a.position == b.position == (5,1) && a.lower_bound == b.lower_bound == 12
    @test [(c.direction,c.routes) for c in a.choices] == [("east",24),("south",20)]
    @test only(b.choices).direction == "south" && only(b.choices).routes == 10
    @test (mixed[1].hidden.total, mixed[1].public_size.total) == (28,31)
    @test (mixed[2].hidden.total, mixed[2].public_size.total) == (35,14)
    @test (mixed[3].hidden.total, mixed[3].public_size.total) == (27,30)
    @test rows[4].runs[2].public_size.status === mixed[5].public_size.status === :succeeded
    @test rows[5].runs[2].public_size.status === mixed[4].public_size.status === :attempt_limit
    for constant in (true,false)
        sample = GridWorldBoundsBenchmark.sweep(1, 1; constant)
        @test all(r -> r.new - r.old == r.gained - r.lost, sample)
    end
    io = IOBuffer()
    Demo.main(["--html"]; io)
    html = String(take!(io))
    @test startswith(html, "<!doctype html>") && !occursin("__BOUNDS_DATA__", html)
    @test_throws ArgumentError Demo.main(["--bad"]; io=devnull)
end
end
