module Chapter227Detour
using LifeAI, Test, JSON3
const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
include(joinpath(ROOT, "scripts", "compare_gridworld_detour.jl"))
include(joinpath(ROOT, "scripts", "transfer_gridworld_routes.jl"))
include(joinpath(ROOT, "benchmarks", "gridworld_exploration.jl"))

explorer(env) = GridWorldExplorer(observe_agent_environment(env); spec_sha256=env.spec.sha256)

@testset "Shortest route counts reflect only the walls already observed" begin
    for spec in GridWorldDetour.examples()
        env = GridWorldEnvironment(spec)
        agent = explorer(env)
        before = copy(agent.passable)
        plan = plan_gridworld_detour(agent)
        @test agent.passable == before && isempty(env.transitions)
        @test plan.status === :ready && plan.method === :detour && plan.lower_bound == 6
        @test plan.action.value == "east"
        @test plan.choices == [(direction="east", routes=10, unknown=4),
                               (direction="south", routes=10, unknown=4)]
        update_gridworld_explorer!(agent, step_agent_environment!(env, plan.action))
        fork = plan_gridworld_detour(agent)
        @test fork.action.value == "south" && fork.lower_bound == 5
        @test fork.choices == [(direction="east", routes=4, unknown=3),
                               (direction="south", routes=6, unknown=3)]
        # Observe the actual deviation rather than the proposed south move.
        update_gridworld_explorer!(agent, step_agent_environment!(env, AgentEnvironmentAction("move","east")))
        @test plan_gridworld_detour(agent).position == (3, 1)
    end
end

@testset "Guidance breaks ties by fewest unknown cells without walking the survey" begin
    target = GridWorldSpec(; id="target", width=4, height=4, start=(1, 1), goal=(4, 4), max_actions=6)
    survey = GridWorldSpec(; id="view", width=4, height=4, start=(1, 4), goal=(2, 4), max_actions=1)
    mktempdir() do dir
        path = joinpath(dir,"survey.jsonl")
        id = only(GridWorldTransfer.learn(path, [survey])).memory_id
        store = load_agent_memory_store(path)
        ctx = select_agent_memory_context(store, "travel", [id])
        source_specs = Dict(id => survey)
        guided = run_gridworld_guided_exploration(target, ctx; store, source_specs, strategy=:detour)
        f = first(guided.frames)
        @test f.visited_cells == 1 && f.action.value == "south"
        @test f.choices == [(direction="east", routes=10, unknown=3),
                            (direction="south", routes=10, unknown=1)]
        @test guided.success && verify_safe_adapter_audit(guided.audit).verified_outcomes == 6
        different = first(GridWorldDetour.examples())
        @test_throws ArgumentError run_gridworld_guided_exploration(different, ctx;
            store, source_specs, strategy=:detour)
    end
end

@testset "Detours certify a budget shortfall, disconnection and terminal states" begin
    function line(width, actions; walls=[])
        GridWorldSpec(; id="line", width, height=1, start=(1,1), goal=(width,1), max_actions=actions, walls)
    end
    isolated = run_gridworld_retries(line(3, 2; walls=[(2,1)]); strategy=:detour)
    @test isolated.status === :unreachable && isolated.verified_outcomes == 0
    @test isnothing(isolated.restart_plan.action) && isnothing(isolated.restart_plan.lower_bound)
    spec = GridWorldSpec(; id="wall", width=3, height=2, start=(1,1), goal=(3,1),
                         max_actions=2, walls=[(2,1)])
    tight = plan_gridworld_detour(explorer(GridWorldEnvironment(spec)))
    @test tight.status === :insufficient_budget && isnothing(tight.action)
    @test tight.lower_bound == 4
    @test_throws ArgumentError run_gridworld_retries(spec; strategy=:other)
    for n in (2, 3)
        env = GridWorldEnvironment(line(n, 1))
        e = explorer(env)
        update_gridworld_explorer!(e, step_agent_environment!(env, AgentEnvironmentAction("move","east")))
        f = plan_gridworld_detour(e)
        @test isnothing(f.action) && isempty(f.choices)
        @test n == 2 ? f.status === :succeeded && f.lower_bound == 0 :
            f.status === :exhausted && isnothing(f.lower_bound)
    end
    many = GridWorldSpec(; id="many", width=40, height=40, start=(1,1), goal=(40,40), max_actions=78)
    first_plan = plan_gridworld_detour(explorer(GridWorldEnvironment(many)))
    @test first_plan.action.value == "east" && all(c -> c.routes == typemax(Int), first_plan.choices)
    huge = explorer(GridWorldEnvironment(line(typemax(Int), 7)))
    fallback = plan_gridworld_detour(huge)
    @test fallback.method === :frontier && isnothing(fallback.choices)
    @test fallback.status === :insufficient_budget && fallback.lower_bound == widen(typemax(Int)) - 1
end

@testset "Large integer coordinates survive observations, journals and replay" begin
    x = typemax(Int) - 2
    spec = GridWorldSpec(; id="far", width=typemax(Int), height=1, start=(x,1),
                         goal=(x+1,1), max_actions=1)
    initial = observe_agent_environment(GridWorldEnvironment(spec))
    @test occursin("[$x,1]", gridworld_memory_query(initial))
    @test plan_gridworld_detour(GridWorldExplorer(initial; spec_sha256=spec.sha256)).action.value == "east"
    mktempdir() do dir
        path = joinpath(dir, "far.jsonl")
        source = only(GridWorldTransfer.learn(path, [spec]))
        store = load_agent_memory_store(path)
        event = validate_agent_environment_memory_record(only(store.records), spec)
        @test event.id == source.memory_id
    end
end

@testset "Retry outcomes include first-try gains and losses, with every move audited" begin
    specs = GridWorldDetour.examples()
    for (i, spec) in enumerate(specs)
        old = run_gridworld_retries(spec)
        @test first(old.attempts).path == first(run_gridworld_retries(spec; strategy=:frontier).attempts).path
        run = run_gridworld_retries(spec; strategy=:detour)
        @test run.verified_outcomes == sum(verify_safe_adapter_audit(a.audit).verified_outcomes for a in run.attempts)
        @test first(run.attempts).success == (i == 1)
        @test first(old.attempts).success == (i == 2)
        @test run.success == (i != 4)
        @test i != 3 || (!old.success && length(run.attempts) == 2)
        for n in 1:length(run.attempts)-1
            prefix = run_gridworld_retries(spec; strategy=:detour, max_attempts=n)
            @test prefix.restart_plan == first(run.attempts[n+1].frames)
        end
    end
    rows = GridWorldDetour.evaluate()
    @test [r.detour.total for r in rows] == [6, 8, 9, 4]
    @test !occursin(r"walls|sha256", JSON3.write(rows))
    io = IOBuffer()
    GridWorldDetour.main(["--html"]; io)
    html = String(take!(io))
    @test occursin("<!doctype html>", html) && !occursin("__DETOUR_DATA__", html)
    @test_throws ArgumentError GridWorldDetour.main(["--wrong"]; io=devnull)
end

@testset "Optimistic bounds and safe moves on all 128 corner layouts" begin
    cells = [(x,y) for x in 1:3 for y in 1:3 if (x,y) ∉ ((1,1),(3,3))]
    for mask in 0:127
        walls = [c for (i,c) in enumerate(cells) if !iszero(mask & (1 << (i-1)))]
        spec = GridWorldSpec(; id="corners", width=3, height=3, start=(1,1),
                             goal=(3,3), max_actions=4, walls)
        run = run_gridworld_retries(spec; strategy=:detour, max_attempts=9)
        dist = GridWorldExplorationBenchmark.distances(spec)
        @test run.success == (get(dist, spec.start, 100) <= 4)
        @test all(a -> all(t -> t.accepted, a.transitions), run.attempts)
        @test all(a -> all(f -> !haskey(dist, f.position) ||
            f.lower_bound <= dist[f.position], a.frames), run.attempts)
    end
end
end
