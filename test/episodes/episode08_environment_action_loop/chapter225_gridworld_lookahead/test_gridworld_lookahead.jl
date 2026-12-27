module Chapter225Lookahead
using LifeAI, Test, JSON3
const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
include(joinpath(ROOT, "scripts", "compare_gridworld_lookahead.jl"))
include(joinpath(ROOT, "benchmarks", "gridworld_exploration.jl"))
const L = GridWorldLookahead

function with_source(f, spec)
    mktempdir() do dir
        path = joinpath(dir, "views.jsonl")
        id = only(L.Transfer.learn(path, [spec])).memory_id
        store = load_agent_memory_store(path)
        context = select_agent_memory_context(store, "next", [id])
        return f(context, (; store, source_specs=Dict(id => spec)))
    end
end

@testset "The action budget applies to projected distance, not uncertainty" begin
    for blocked in (true, false)
        d = L.examples(blocked, 8)
        with_source(d.source) do ctx, opts
            before = read(opts.store.path)
            trial(budget) = run_gridworld_guided_exploration(L.examples(blocked, budget).target,
                ctx; opts..., strategy=:lookahead)
            guided = run_gridworld_guided_exploration(d.target, ctx; opts...)
            old = run_gridworld_guided_exploration(d.target, ctx; opts..., strategy=:frontier)
            @test guided.frames == old.frames
            @test first(old.frames).action.value == "south"
            @test old.success == !blocked
            @test !hasproperty(first(old.frames), :chosen)
            run = trial(8)
            @test run.success && run.verified_outcomes == 8
            @test run.path == [(1, 2), (1, 1), (2, 1), (3, 1), (3, 2), (3, 3), (4, 3), (5, 3), (5, 2)]
            @test run.views == old.views && run.sources == old.sources
            @test run.store_sha256 == ctx.store_sha256 && run.context_sha256 == ctx.rendered_sha256
            @test length(run.frames) == length(run.path)
            d0 = first(run.frames)
            @test d0.lower_bound == d0.optimistic.projected_steps == 6
            @test d0.chosen.projected_steps == d0.remaining_actions == 8
            @test d0.chosen.score == d0.optimistic.score == 10
            @test d0.optimistic.uncertainty == 4 && d0.chosen.uncertainty == 2
            @test d0.chosen.via == (3, 3) && d0.chosen.probe == (4, 3)
            @test d0.optimistic.via == (1, 3) && d0.optimistic.probe == (2, 3)
            @test d0.action.value == d0.chosen.direction == "north"
            @test d0.visited_cells == 1 && d0.chosen.known_steps == 5
            @test last(run.frames).status === :succeeded
            @test isnothing(last(run.frames).chosen) && last(run.frames).lower_bound == 0
            @test verify_safe_adapter_audit(run.audit).verified_outcomes == 8
            tight = trial(6)
            f = first(tight.frames)
            @test f.action.value == "south" && f.chosen == f.optimistic
            @test f.chosen.score > f.remaining_actions == f.lower_bound == 6
            @test tight.success == !blocked
            @test tight.verified_outcomes == (blocked ? 1 : 6)
            insufficient = trial(5)
            @test insufficient.status === :insufficient_budget
            @test only(insufficient.frames).lower_bound == 6
            @test isnothing(only(insufficient.frames).chosen)
            @test isempty(insufficient.transitions) && insufficient.verified_outcomes == 0
            @test read(opts.store.path) == before
            @test_throws ArgumentError run_gridworld_guided_exploration(d.target, ctx; opts..., strategy=:bad)
            append_agent_memory!(opts.store, "stale")
            @test_throws ArgumentError trial(8)
        end
    end
end

@testset "One observed position can connect two previously seen open neighbors" begin
    g = (; width=5, height=1, max_actions=4)
    source = GridWorldSpec(; g..., id="survey", start=(3, 1), goal=(4, 1))
    target = GridWorldSpec(; g..., id="longer", start=(1, 1), goal=(5, 1))
    with_source(source) do ctx, opts
        run = run_gridworld_guided_exploration(target, ctx; opts..., strategy=:lookahead)
        @test only(run.views).position == source.start
        @test run.success && run.verified_outcomes == 4
        @test all(f -> isnothing(f.chosen.probe) && f.chosen.uncertainty == 0, run.frames[1:end-1])
        @test first(run.frames).chosen.known_steps == 4
        @test first(run.frames).chosen.via == target.goal
    end
end

function explorer(env)
    return GridWorldExplorer(observe_agent_environment(env); spec_sha256=env.spec.sha256)
end

@testset "Lookahead replans from actual local observations, including terminal states" begin
    spec = GridWorldSpec(; id="deviation", width=3, height=1, start=(1, 1), goal=(3, 1), max_actions=2)
    env = GridWorldEnvironment(spec)
    agent = explorer(env)
    before = deepcopy(agent.passable)
    plan = plan_gridworld_lookahead(agent)
    @test plan == plan_gridworld_lookahead(agent)
    @test agent.passable == before && length(agent.visited) == 1 && isempty(env.transitions)
    @test plan.status === :ready && plan.action.value == "east"
    for state in (:insufficient_budget, :exhausted)
        transition = step_agent_environment!(env, AgentEnvironmentAction("move", "north"))
        update_gridworld_explorer!(agent, transition)
        after = plan_gridworld_lookahead(agent)
        @test after.status === state && isnothing(after.action) && isnothing(after.chosen)
    end
    separated = GridWorldSpec(; id="island", width=3, height=1, start=(1, 1), goal=(3, 1),
                              walls=[(2, 1)], max_actions=12)
    unreachable = plan_gridworld_lookahead(explorer(GridWorldEnvironment(separated)))
    @test unreachable.status === :unreachable && isnothing(unreachable.optimistic)
    @test isnothing(unreachable.lower_bound) && isnothing(unreachable.action)
end

@testset "On all 128 corner layouts lookahead dispatches only known legal moves" begin
    endpoints = ((1, 1), (3, 3))
    free = [(x, y) for x in 1:3 for y in 1:3 if (x, y) ∉ endpoints]
    reached = 0
    for mask in 0:127
        walls = [p for (i, p) in enumerate(free) if !iszero(mask & (1 << (i - 1)))]
        spec = GridWorldSpec(; id="grid", width=3, height=3, start=first(endpoints),
                             goal=last(endpoints), walls, max_actions=64)
        env = GridWorldEnvironment(spec)
        agent = explorer(env)
        distances = GridWorldExplorationBenchmark.distances(spec)
        while true
            f = plan_gridworld_lookahead(agent)
            if haskey(distances, env.position)
                @test 0 <= f.lower_bound <= distances[env.position]
            end
            if f.status !== :ready
                @test f.status === (haskey(distances, spec.start) ? :succeeded : :unreachable)
                reached += env.success
                break
            end
            @test f.action.value in gridworld_legal_actions(env)
            @test f.lower_bound <= f.chosen.projected_steps <= f.remaining_actions
            @test agent.passable[f.chosen.via]
            @test isnothing(f.chosen.probe) || !haskey(agent.passable, f.chosen.probe)
            transition = step_agent_environment!(env, f.action)
            @test transition.accepted
            update_gridworld_explorer!(agent, transition)
        end
    end
    @test reached == 51
end

@testset "Immediate simulation dispatch preserves completion, errors and pending workers" begin
    for eager in (true, false)
        ok, value, worker = LifeAI._run_with_timeout(() -> 42, 1.0; eager)
        @test ok === :ok && value === 42
        wait(worker)
        failed, err, worker = LifeAI._run_with_timeout(() -> error("move failed"), 1.0; eager)
        @test failed === :error && err isa ErrorException
        wait(worker)
        gate = Channel{Nothing}(1)
        timed, value, worker = LifeAI._run_with_timeout(() -> take!(gate), 0.01; eager)
        try
            @test timed === :timed_out && isnothing(value) && !istaskdone(worker)
        finally
            put!(gate, nothing)
            wait(worker)
        end
        @test istaskdone(worker)
    end
end

function output(args)
    io = IOBuffer()
    L.main(args; io)
    return String(take!(io))
end

@testset "Counterfactual pair shares its initial evidence and decision" begin
    report = JSON3.read(output(["--json"]))
    @test [pair.budget for pair in report] == [6, 8, 10]
    for pair in report
        @test pair.open.views == pair.blocked.views
        for side in (:frontier, :lookahead)
            @test first(pair.open[side].frames) == first(pair.blocked[side].frames)
        end
    end
    @test report[3].blocked.frontier.verified_outcomes == 10
    @test report[3].open.frontier.verified_outcomes == 6
    @test occursin("blocked budget=8 first=north", output(String[]))
    @test occursin("--html", output(["-h"]))
    @test_throws ArgumentError output(["--both"])
    @test_throws ArgumentError output(["--html", "--json"])
    html = output(["--html"])
    @test !occursin("__LOOKAHEAD_DATA__", html)
    @test !occursin(r"(?:src|href)\s*=|@import|https?://"i, html)
end
end
