module Chapter224Guidance
using LifeAI, Test, JSON3
include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "guide_gridworld_exploration.jl"))
const G = GridWorldGuidance

function with_views(f, specs)
    mktempdir() do dir
        path = joinpath(dir, "survey.jsonl")
        learned = G.Transfer.learn(path, specs)
        store = load_agent_memory_store(path)
        ids = [s.memory_id for s in learned]
        context = select_agent_memory_context(store, "cross", ids)
        source_specs = Dict(s.memory_id => s.spec for s in learned)
        f(context, (; store, source_specs), ids)
    end
end

@testset "Remembered local views expose a detour without supplying a complete route" begin
    d = G.examples()
    with_views([d.survey]) do ctx, opts, ids
        before = read(opts.store.path)
        target = d.target(6)
        @test plan_gridworld_transfer(target, ctx; opts...).status === :no_known_route
        cold = run_gridworld_navigation(target, ctx; opts...)
        @test cold.mode === :explore && cold.status === :insufficient_budget
        @test cold.path == [(1, 2), (1, 1), (2, 1)]
        run = run_gridworld_guided_exploration(target, ctx; opts...)
        @test run.success && run.mode === :guided && isnothing(run.plan)
        @test run.status === :succeeded && run.verified_outcomes == 6
        @test run.path == [(1, 2), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (5, 2)]
        @test run.path == [f.position for f in run.frames]
        @test [f.lower_bound for f in run.frames] == 6:-1:0
        @test [f.visited_cells for f in run.frames] == 1:7
        @test [v.source_step for v in run.views] == [0, 1, 3, 4, 5]
        @test all(v -> v.memory_id == only(ids), run.views)
        @test all(v -> v.position != d.survey.goal, run.views)
        @test first(run.frames).frontier == d.survey.goal
        @test first(run.frames).frontier_from == (2, 3)
        @test run.views[first(run.frames).view_index].source_step == 5
        @test isnothing(run.frames[3].view_index)
        @test all(f -> isnothing(f.view_index), run.frames[3:end])
        @test run.frames[4].frontier == (4, 3)
        @test isnothing(last(run.frames).action) && isnothing(last(run.frames).frontier_from)
        @test [f.action for f in run.frames[1:end-1]] == [t.action for t in run.transitions]
        @test [f.state_sha256 for f in run.frames[2:end]] == [t.after_state_sha256 for t in run.transitions]
        @test verify_safe_adapter_audit(run.audit).verified_outcomes == length(run.transitions)
        @test run.store_sha256 == agent_memory_fingerprint(opts.store)
        @test ctx.rendered_sha256 == run.context_sha256
        @test only(run.sources).spec_sha256 == d.survey.sha256
        tight = run_gridworld_guided_exploration(d.target(5), ctx; opts...)
        @test tight.status === :insufficient_budget && !tight.success
        @test only(tight.frames).lower_bound == 6 && isempty(tight.transitions)
        @test verify_safe_adapter_audit(tight.audit).verified_outcomes == 0
        @test read(opts.store.path) == before
    end
end

@testset "Terminal views do not reveal hidden geometry or seed fake visits" begin
    d = G.examples()
    function trial(walls)
        grid = (; width=5, height=3, walls)
        old = GridWorldSpec(; grid..., id="early", start=(1, 1), goal=(2, 1), max_actions=12)
        spec = GridWorldSpec(; grid..., id="cross", start=(1, 2), goal=(5, 2), max_actions=10)
        with_views([old]) do ctx, opts, ids
            run_gridworld_guided_exploration(spec, ctx; opts...)
        end
    end
    blocked = trial(d.grid.walls)
    open = trial(filter(!=((3, 1)), d.grid.walls))
    @test only(blocked.views).position == only(open.views).position == (1, 1)
    @test only(blocked.views).legal_actions == only(open.views).legal_actions
    @test blocked.path[1:3] == open.path[1:3] == [(1, 2), (1, 1), (2, 1)]
    @test blocked.frames[3].action.value == "west"
    @test open.frames[3].action.value == "east"
    @test blocked.success && open.success
    @test blocked.verified_outcomes == 10 && open.verified_outcomes == 6
    with_views([d.early, d.survey]) do ctx, opts, ids
        run = run_gridworld_guided_exploration(d.target(6), ctx; opts...)
        @test run.success && length(run.views) == 5
        @test first(run.views).memory_id == first(ids)
        @test run.views[2].memory_id == last(ids)
        @test first(run.frames).visited_cells == 1
        # A surveyed cell can itself become the next goal.
        back = GridWorldSpec(; d.grid..., id="back", start=(3, 3), goal=(1, 1), max_actions=4)
        other = run_gridworld_guided_exploration(back, ctx; opts...)
        @test other.success && other.verified_outcomes == 4
        @test first(other.frames).frontier == back.goal
        @test first(other.frames).view_index !== nothing
        @test last(other.path) == back.goal
    end
end

@testset "Opt-in exploration can try a previously untaken exit" begin
    g = (; width=3, height=2, max_actions=8)
    a = GridWorldSpec(; g..., id="a", start=(1, 1), goal=(1, 2))
    b = GridWorldSpec(; g..., id="b", start=(1, 2), goal=(3, 2))
    c = GridWorldSpec(; g..., id="c", start=(3, 2), goal=(3, 1))
    target = GridWorldSpec(; g..., id="short", start=a.start, goal=c.goal, max_actions=2)
    with_views([a, b, c]) do ctx, opts, ids
        direct = run_gridworld_navigation(target, ctx; opts...)
        @test direct.mode === :abstain && direct.status === :insufficient_budget
        @test direct.plan.required_steps == 4 && direct.verified_outcomes == 0
        run = run_gridworld_guided_exploration(target, ctx; opts...)
        @test run.success && run.path == [(1, 1), (2, 1), (3, 1)]
        @test first(run.frames).frontier == (2, 1)
        @test all(f -> isnothing(f.view_index), run.frames)
    end
    island = (; width=3, height=2, walls=[(2, 1), (2, 2)], max_actions=5)
    left = GridWorldSpec(; island..., id="left", start=(1, 1), goal=(1, 2))
    other = GridWorldSpec(; island..., id="right", start=(1, 2), goal=(3, 2))
    with_views([left]) do ctx, opts, ids
        blocked = run_gridworld_guided_exploration(other, ctx; opts...)
        @test blocked.status === :unreachable
        @test blocked.verified_outcomes == 0 && isnothing(only(blocked.frames).lower_bound)
    end
end

@testset "Validate every source before dispatching guided exploration" begin
    d = G.examples()
    with_views([d.survey, d.early]) do ctx, opts, ids
        spec = d.target(6)
        other = GridWorldSpec(; d.grid..., id="other", start=spec.start,
                             goal=spec.goal, max_actions=6, walls=[d.grid.walls; (4, 1)])
        @test_throws ArgumentError run_gridworld_guided_exploration(other, ctx; opts...)
        wrong = Dict(id => d.survey for id in ids)
        @test_throws ArgumentError run_gridworld_guided_exploration(spec, ctx; store=opts.store, source_specs=wrong)
        delete!(wrong, last(ids))
        @test_throws ArgumentError run_gridworld_guided_exploration(spec, ctx; store=opts.store, source_specs=wrong)
        opts.store.poisoned = true
        @test_throws ArgumentError run_gridworld_guided_exploration(spec, ctx; opts...)
        opts.store.poisoned = false
        append_agent_memory!(opts.store, "later entry")
        @test_throws ArgumentError run_gridworld_guided_exploration(spec, ctx; opts...)
    end
end

function output(args)
    io = IOBuffer()
    G.main(args; io)
    return String(take!(io))
end

@testset "Evidence-only guided navigation player" begin
    report = JSON3.read(output(["--json"]))
    @test report.survey.cold.verified_outcomes == 10 && report.survey.guided.verified_outcomes == 6
    @test report.early.guided.verified_outcomes == 10
    @test report.tight.cold.status == "insufficient_budget" && report.tight.guided.status == "succeeded"
    @test report.short.guided.verified_outcomes == 0
    @test report.detour.cold.verified_outcomes == 8 && report.detour.guided.verified_outcomes == 10
    @test first(report.detour.guided.frames).direction == "south"
    @test first(report.detour.cold.frames).direction == "north"
    @test first(report.detour.guided.frames).lower_bound == 6
    @test report.detour.guided.frames[3].lower_bound == 8
    @test all(row -> row.transfer == "no_known_route" && !haskey(row, :walls), values(report))
    @test occursin("survey budget=10 views=5 cold=succeeded/10 guided=succeeded/6", output(String[]))
    @test occursin("--html", output(["--help"]))
    @test_throws ArgumentError output(["--other"])
    @test_throws ArgumentError output(["--json", "--html"])
    html = output(["--html"])
    @test occursin("chapter223/survey", html) && !occursin("__GUIDANCE_DATA__", html)
    @test !occursin(r"(?:src|href)\s*=|@import|https?://"i, html)
end
end
