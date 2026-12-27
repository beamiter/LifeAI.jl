module Chapter226Retries
using LifeAI, Test, JSON3
const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
include(joinpath(ROOT, "scripts", "retry_gridworld.jl"))
include(joinpath(ROOT, "benchmarks", "gridworld_exploration.jl"))

@testset "Retries learn the last nonterminal view and preserve an audited prefix" begin
    spec = first(GridWorldRetries.examples())
    cold = run_gridworld_navigation(spec)
    run = run_gridworld_retries(spec)
    one, two, three = run.attempts
    @test run.success && run.status === :succeeded && isnothing(run.restart_plan)
    @test cold.transitions == one.transitions && cold.path == [(1, 2), (1, 1)]
    @test one.status === two.status === :insufficient_budget
    @test two.path == [(1, 2), (1, 3), (2, 3), (3, 3), (3, 2)]
    @test three.path == [(1, 2), (1, 3), (2, 3), (3, 3), (4, 3), (5, 3), (5, 2)]
    @test [a.prior_views for a in run.attempts] == [0, 2, 6]
    @test length(run.views) == length(unique(v.position for v in run.views)) == 8
    @test run.views[2].position == last(one.path) && run.views[2].source_step == 1
    @test all(v -> v.position != spec.goal, run.views)
    @test run.verified_outcomes == 11
    @test first(three.frames).view_index == 5
    for (i, a) in enumerate(run.attempts)
        @test verify_safe_adapter_audit(a.audit).verified_outcomes == length(a.transitions) <= 6
        replay = replay_gridworld_actions(spec, [t.action.value for t in a.transitions])
        @test replay.environment.transitions == a.transitions
        @test first(a.frames).visited_cells == 1 && first(a.frames).remaining_actions == 6
        @test all(f -> isnothing(f.view_index) || 1 <= f.view_index <= a.prior_views, a.frames)
        earlier = run_gridworld_retries(spec; max_attempts=i)
        @test earlier.views == filter(v -> v.attempt <= i, run.views)
        @test last(earlier.attempts).frames == a.frames
        if i < 3
            @test earlier.status === :attempt_limit && !earlier.success
            @test earlier.restart_plan == first(run.attempts[i+1].frames)
        end
    end
    for v in run.views
        a = run.attempts[v.attempt]
        @test v.position == a.path[1+v.source_step]
        obs = v.source_step == 0 ? observe_agent_environment(GridWorldEnvironment(spec)) :
            a.transitions[v.source_step].observation
        @test !obs.terminal && v.legal_actions == collect(JSON3.read(obs.rendered).legal_actions)
    end
end

@testset "A retry limit, an unreachable goal and an over-budget restart are distinct" begin
    fork, closed, short, fourth = GridWorldRetries.examples()
    blocked = run_gridworld_retries(closed; max_attempts=100)
    @test blocked.status === :unreachable && length(blocked.attempts) == 2
    @test isnothing(blocked.restart_plan.lower_bound)
    unblocked = run_gridworld_retries(fork)
    @test first(blocked.attempts).path == first(unblocked.attempts).path
    @test blocked.views[1:2] == unblocked.views[1:2]
    @test first(blocked.attempts[2].frames).action == first(unblocked.attempts[2].frames).action
    tight = run_gridworld_retries(short)
    @test tight.status === :insufficient_budget && length(tight.attempts) == 1
    @test tight.restart_plan.lower_bound > short.max_actions
    @test run_gridworld_retries(fourth).status === :attempt_limit
    @test run_gridworld_retries(fourth; max_attempts=Int32(4)).success
    for limit in (0, -1, true, false, 2.0, big(typemax(Int)) + 1)
        @test_throws ArgumentError run_gridworld_retries(fork; max_attempts=limit)
    end
    isolated = GridWorldSpec(; id="alone", width=2, height=2, start=(1, 1),
                             goal=(2, 2), walls=[(1, 2), (2, 1)], max_actions=2)
    result = run_gridworld_retries(isolated; max_attempts=typemax(Int))
    @test result.status === :unreachable && only(result.attempts).verified_outcomes == 0
    @test only(result.views).source_step == 0
end

@testset "Three feasible 4×4 layouts need a fourth attempt at six steps" begin
    for extra in ([(4, 2)], [(4, 3)], [(4, 2), (4, 3)])
        walls = vcat([(2, 3), (3, 3)], extra)
        spec = GridWorldSpec(; id="four", width=4, height=4, start=(1, 1), goal=(4, 4),
                             walls, max_actions=6)
        run = run_gridworld_retries(spec; max_attempts=4)
        @test run.success && length(run.attempts) == 4
        @test last(run.attempts).path == [(1, 1), (1, 2), (1, 3), (1, 4), (2, 4), (3, 4), (4, 4)]
    end
end

@testset "Retry player exports only observable evidence and cumulative costs" begin
    report = GridWorldRetries.evaluate()
    @test [r.status for r in report] == [:succeeded, :unreachable, :insufficient_budget, :succeeded]
    @test [length(r.attempts) for r in report] == [3, 2, 1, 4]
    for r in report
        @test r.verified_outcomes == sum(a -> a.verified_outcomes, r.attempts)
        @test all(a -> length(a.frames) == a.verified_outcomes + 1, r.attempts)
        @test !occursin(r"walls|sha256", JSON3.write(r))
    end
    @test first(report[1].attempts) == first(report[2].attempts)
    @test_throws ArgumentError GridWorldRetries.main(["--other"]; io=devnull)
end

@testset "All 3×3 corner layouts respect each reset and match the oracle with enough retries" begin
    cells = [(x, y) for x in 1:3 for y in 1:3 if (x, y) ∉ ((1, 1), (3, 3))]
    for mask in 0:127
        walls = [p for (i, p) in enumerate(cells) if !iszero(mask & (1 << (i - 1)))]
        spec = GridWorldSpec(; id="retry", width=3, height=3, start=(1, 1), goal=(3, 3),
                             max_actions=4, walls)
        run = run_gridworld_retries(spec; max_attempts=9)
        distances = GridWorldExplorationBenchmark.distances(spec)
        @test run.success == (get(distances, spec.start, 100) <= 4)
        @test run.status !== :attempt_limit
        @test run.verified_outcomes == sum(length(a.path)-1 for a in run.attempts)
        @test all(a -> a.path[1] == spec.start && length(a.path) <= 5, run.attempts)
        @test all(a -> all(t -> t.accepted, a.transitions), run.attempts)
    end
end
end
