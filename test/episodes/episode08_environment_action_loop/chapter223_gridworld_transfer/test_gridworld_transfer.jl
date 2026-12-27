module Chapter223Transfer
using LifeAI, Test, JSON3
include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "transfer_gridworld_routes.jl"))
const T = GridWorldTransfer

function with_sources(f, specs=T.examples().sources)
    mktempdir() do dir
        path = joinpath(dir, "memory.jsonl")
        sources = T.learn(path, specs)
        store = load_agent_memory_store(path)
        ids = [s.memory_id for s in sources]
        context = select_agent_memory_context(store, "verified routes", ids)
        bindings = Dict(s.memory_id => s.spec for s in sources)
        return f(store, context, bindings, ids)
    end
end

@testset "Transfer only traversed moves and attach directional source evidence" begin
    d = T.examples()
    with_sources() do store, context, bindings, ids
        before = read(store.path)
        env = GridWorldEnvironment(d.target)
        options = (; store, source_specs=bindings)
        plan = plan_gridworld_transfer(env, context; options...)
        @test plan == plan_gridworld_transfer(d.target, context; options...)
        @test plan.status === :ready
        @test plan.required_steps == plan.remaining_actions == 6
        @test plan.state_sha256 == observe_agent_environment(env).state_sha256
        @test plan.store_sha256 == agent_memory_fingerprint(store)
        @test plan.context_sha256 == context.rendered_sha256
        @test [s.memory_id for s in plan.sources] == ids
        @test [s.task_id for s in plan.sources] == ["west", "east"]
        @test [s.spec_sha256 for s in plan.sources] == [s.sha256 for s in d.sources]
        @test [s.direction for s in plan.steps] == ["south", "east", "east", "east", "east", "north"]
        @test [s.source_step for s in plan.steps] == [3, 2, 1, 1, 2, 3]
        @test all(s -> s.reversed && s.memory_id == ids[1], plan.steps[1:3])
        @test all(s -> !s.reversed && s.memory_id == ids[2], plan.steps[4:6])
        @test isempty(env.transitions) && env.actions == 0
        @test_throws ArgumentError plan_gridworld_memory_route(env, context; store)
        @test_throws ArgumentError select_gridworld_memory_context(store, d.target, "query", ids)
        for id in ids
            single = select_agent_memory_context(store, "query", [id])
            gap = plan_gridworld_transfer(env, single; options...)
            @test gap.status === :no_known_route
            @test isnothing(gap.required_steps) && isempty(gap.steps)
        end
        tight = plan_gridworld_transfer(d.tight, context; options...)
        @test tight.status === :insufficient_budget && isempty(tight.steps)
        @test tight.required_steps == 6 && tight.remaining_actions == 5
        @test read(store.path) == before
        for (i, step) in enumerate(plan.steps)
            step_agent_environment!(env, AgentEnvironmentAction("move", step.direction))
            current = plan_gridworld_transfer(env, context; options...)
            @test current.required_steps == 6 - i
            @test current.steps == plan.steps[i+1:end]
            @test current.status === (i == 6 ? :succeeded : :ready)
        end
        @test env.success && read(store.path) == before
    end
end

@testset "Different geometry, source substitution and stale histories fail closed" begin
    d = T.examples()
    with_sources() do store, context, bindings, ids
        plan(spec) = plan_gridworld_transfer(spec, context; store, source_specs=bindings)
        for other in ((; walls=[d.grid.walls; (4, 1)]), (; width=6), (; height=4))
            spec = GridWorldSpec(; d.grid..., id="other", start=d.target.start,
                                 goal=d.target.goal, max_actions=6, other...)
            @test_throws ArgumentError plan(spec)
        end
        @test_throws UndefKeywordError plan_gridworld_transfer(d.target, context; source_specs=bindings)
        # Even when only the first route is needed, replay and verify the other record.
        wrong = copy(bindings)
        wrong[ids[2]] = bindings[ids[1]]
        @test_throws ArgumentError plan_gridworld_transfer(d.sources[1], context; store, source_specs=wrong)
        delete!(wrong, ids[2])
        @test_throws ArgumentError plan_gridworld_transfer(d.sources[1], context; store, source_specs=wrong)
        spec = d.target
        forged = GridWorldSpec(spec.id, spec.width, spec.height, spec.start, spec.goal,
                               spec.walls, spec.max_actions, repeat("0", 64))
        @test_throws ArgumentError plan(forged)
        env = GridWorldEnvironment(spec)
        env.position = spec.goal
        @test_throws ArgumentError plan(env)
        store.poisoned = true
        @test_throws ArgumentError plan(spec)
        store.poisoned = false
        original = store.records[2]
        store.records[2] = AgentMemoryRecord(original.id, original.sequence,
            original.text, copy(original.metadata), repeat("0", 64))
        altered = select_agent_memory_context(store, "query", ids)
        @test_throws ArgumentError plan_gridworld_transfer(spec, altered; store, source_specs=bindings)
        store.records[2] = original
        append_agent_memory!(store, "new unrelated record")
        @test_throws ArgumentError plan(spec)
    end
end

@testset "Unknown shortcuts are never inferred from the map" begin
    g = (; width=3, height=2, max_actions=8)
    a = GridWorldSpec(; g..., id="a", start=(1, 1), goal=(1, 2))
    b = GridWorldSpec(; g..., id="b", start=(1, 2), goal=(3, 2))
    c = GridWorldSpec(; g..., id="c", start=(3, 2), goal=(3, 1))
    target = GridWorldSpec(; g..., id="short", start=a.start, goal=c.goal)
    with_sources([a, b, c]) do store, context, bindings, ids
        plan(spec) = plan_gridworld_transfer(spec, context; store, source_specs=bindings)
        @test length(gridworld_shortest_actions(target)) == 2
        @test plan(target).required_steps == 4
        # Walking into a previously unseen side cell makes a return edge available.
        env = GridWorldEnvironment(target)
        step_agent_environment!(env, AgentEnvironmentAction("move", "east"))
        step_agent_environment!(env, AgentEnvironmentAction("move", "north"))
        route = plan(env)
        @test route.required_steps == 5 && route.remaining_actions == 6
        next = first(route.steps)
        @test isnothing(next.memory_id) && next.reversed && next.source_step == 1
        @test next.direction == "west"
        @test env.position == (2, 1) && env.actions == 2
        tiny = GridWorldSpec(; g..., id="tiny", start=a.start, goal=c.goal, max_actions=2)
        @test plan(tiny).status === :insufficient_budget
        exhausted = GridWorldEnvironment(tiny)
        for _ in 1:2
            step_agent_environment!(exhausted, AgentEnvironmentAction("move", "west"))
        end
        @test plan(exhausted).status === :exhausted
        @test isempty(plan(exhausted).steps)
    end
end

@testset "Navigation explores only when evidence is missing" begin
    d = T.examples()
    large = GridWorldSpec(; id="large", width=2, height=1, start=(1, 1),
                          goal=(2, 1), max_actions=4097)
    @test run_gridworld_navigation(large).audit.policy.max_idempotency_entries == large.max_actions
    with_sources() do store, context, bindings, ids
        before = read(store.path)
        navigate(spec; kwargs...) = run_gridworld_navigation(spec, context;
            store, source_specs=bindings, kwargs...)
        direct = navigate(d.target)
        @test direct.mode === :transfer && direct.success
        @test direct.status === :succeeded && direct.plan.status === :ready
        @test direct.verified_outcomes == direct.plan.required_steps == 6
        fresh = run_gridworld_navigation(d.unseen)
        fallback = navigate(d.unseen)
        @test fresh.mode === fallback.mode === :explore
        @test isnothing(fresh.plan) && fallback.plan.status === :no_known_route
        @test fallback.path == fresh.path && last(fallback.path) == d.unseen.goal
        @test fallback.success && fallback.status === :succeeded
        abstain = navigate(d.unseen; explore_on_miss=false)
        @test abstain.status === :no_known_route
        tight = navigate(d.tight)
        @test tight.status === :insufficient_budget
        for row in (tight, abstain)
            @test row.mode === :abstain && !row.success
            @test isempty(row.transitions) && row.verified_outcomes == 0
        end
        for row in (direct, fresh, fallback, tight, abstain)
            audit = verify_safe_adapter_audit(row.audit)
            @test audit.verified_outcomes == row.verified_outcomes == length(row.transitions)
            @test length(row.path) == row.verified_outcomes + 1
        end
        @test read(store.path) == before
        @test_throws ArgumentError run_gridworld_navigation(d.unseen, context; store, source_specs=Dict())
        append_agent_memory!(store, "unrelated")
        @test_throws ArgumentError navigate(d.unseen)
    end
end

function output(args)
    io = IOBuffer()
    T.main(args; io)
    return String(take!(io))
end

@testset "Transfer CLI verifies both sources and abstains on missing evidence" begin
    report = JSON3.read(output(["--json"]))
    @test report.both.success && report.both.verified_outcomes == 6
    @test report.both.path[1] == report.both.start && report.both.path[end] == report.both.goal
    for row in (report.left, report.right, report.unseen)
        @test row.plan.status == "no_known_route"
        @test !row.success && row.verified_outcomes == 0
    end
    @test report.tight.plan.status == "insufficient_budget" && report.tight.verified_outcomes == 0
    @test report.fallback.plan.status == "no_known_route" && report.fallback.mode == "explore"
    @test report.fallback.success && report.fallback.path[end] == report.unseen.goal
    @test report.cold.status == "insufficient_budget" && report.cold.actions == 2
    @test occursin("both ready required=6", output(String[]))
    @test occursin("--json", output(["--help"]))
    @test_throws ArgumentError output(["--html", "--json"])
    @test_throws ArgumentError output(["--other"])
    html = output(["--html"])
    @test occursin("chapter223/west", html) && !occursin("__TRANSFER_DATA__", html)
    @test !occursin(r"(?:src|href)\s*=|@import|https?://"i, html)
end
end
