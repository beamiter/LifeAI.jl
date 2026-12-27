module Chapter228Tradeoff
using LifeAI, Test, JSON3
const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
include(joinpath(ROOT, "scripts", "compare_gridworld_tradeoff.jl"))
include(joinpath(ROOT, "benchmarks", "gridworld_tradeoff.jl"))
const Demo = GridWorldTradeoff
const Benchmark = GridWorldTradeoffBenchmark

explorer(spec) = GridWorldExplorer(observe_agent_environment(GridWorldEnvironment(spec)); spec_sha256=spec.sha256)

@testset "Physical budget bounds the options independently of unknown cost" begin
    walls = [(x,2) for x in 2:6]
    Demo.survey(walls) do run, _
        @test_throws ArgumentError run(; unknown_cost=2)
        free = run(; strategy=:tradeoff, unknown_cost=0)
        normal = run(; strategy=:tradeoff)
        high = run(; strategy=:tradeoff, unknown_cost=typemax(Int))
        f = first(normal.frames)
        @test f.lower_bound == 6 && f.unknown_cost == 1
        @test f.options == [(steps=6, unknown=4, direction="east", routes=1),
                            (steps=10, unknown=0, direction="south", routes=1)]
        @test f.chosen == last(f.options) && f.action.value == "south"
        @test free.success && free.verified_outcomes == 6
        @test normal.success && normal.path == high.path && normal.verified_outcomes == 10
        @test all(t -> t.chosen.unknown == 0, normal.frames[1:end-1])
        @test verify_safe_adapter_audit(high.audit).verified_outcomes == 10
    end
    Demo.survey(walls; budget=9) do run, _
        result = run(; strategy=:tradeoff, unknown_cost=typemax(Int))
        @test result.success && only(first(result.frames).options).steps == 6
    end
end

@testset "Decisions depend only on observed cells and preserve retry evidence" begin
    walls = Benchmark.layouts(2270818, 500)[2][58]
    spec = GridWorldSpec(; id="sample558", width=8, height=8, start=(1,1), goal=(8,8),
                         walls, max_actions=18)
    short = run_gridworld_retries(spec; strategy=:tradeoff, max_attempts=2)
    run = run_gridworld_retries(spec; strategy=:tradeoff)
    @test run.success && length(run.attempts) == 3 && run.verified_outcomes == 41
    @test short.status === :attempt_limit && short.restart_plan == first(run.attempts[3].frames)
    @test short.restart_plan.options == [(steps=14, unknown=11, direction="south", routes=15),
                                         (steps=16, unknown=6, direction="east", routes=10),
                                         (steps=18, unknown=3, direction="south", routes=16)]
    @test short.restart_plan.chosen == last(short.restart_plan.options)
    @test all(a -> a.verified_outcomes == verify_safe_adapter_audit(a.audit).verified_outcomes, run.attempts)
    @test first(run_gridworld_retries(spec; strategy=:tradeoff, unknown_cost=0).attempts).frames[1].unknown_cost == 0
    for invalid in (true, 0.5, -1, big(typemax(Int))+1)
        @test_throws ArgumentError run_gridworld_retries(spec; strategy=:tradeoff, unknown_cost=invalid)
    end
    @test_throws ArgumentError run_gridworld_retries(spec; strategy=:detour, unknown_cost=0)
end

@testset "Bounded search, saturated counts and terminal decisions" begin
    square(w) = GridWorldSpec(; id="square", width=w, height=w, start=(1,1), goal=(w,w),
                              max_actions=78)
    agent = explorer(square(40))
    initial = copy(agent.passable)
    f = plan_gridworld_tradeoff(agent)
    @test f.chosen == (steps=78, unknown=76, direction="east", routes=typemax(Int))
    @test agent.passable == initial
    limited = LifeAI._gridworld_tradeoff_decision(agent, nothing, 1; max_expansions=1)
    @test limited.method === :detour && isnothing(limited.options) && isnothing(limited.chosen)
    huge = plan_gridworld_tradeoff(explorer(square(typemax(Int))))
    @test huge.method === :frontier && huge.status === :insufficient_budget && isnothing(huge.options)
    line(n, walls) = GridWorldSpec(; id="line", width=3, height=1, start=(1,1), goal=(3,1),
                                    walls, max_actions=n)
    blocked = plan_gridworld_tradeoff(explorer(line(2, [(2,1)])))
    @test blocked.status === :unreachable && isempty(blocked.options) && isnothing(blocked.lower_bound)
    tight = plan_gridworld_tradeoff(explorer(line(1, [])))
    @test tight.status === :insufficient_budget && tight.lower_bound == 2 && isnothing(tight.action)
    for n in 1:2
        spec = line(n, [])
        env, e = GridWorldEnvironment(spec), explorer(spec)
        for _ in 1:n
            update_gridworld_explorer!(e, step_agent_environment!(env, AgentEnvironmentAction("move", "east")))
        end
        t = plan_gridworld_tradeoff(e)
        @test t.status === (n == 1 ? :exhausted : :succeeded)
        @test isnothing(t.chosen) && isnothing(t.action) && isempty(t.options)
    end
end

# Independent forward enumeration with no upper map boundary. Revisits
# cannot improve the number of unknown cells at a given or shorter length.
function enumerate_options(e)
    dirs = ("north","east","south","west")
    deltas = ((0,-1),(1,0),(0,1),(-1,0))
    counts = Dict{Tuple{Int,Int,Int},Int}()
    seen = Set([e.position])
    function visit(cell, steps, unknown, first_exit)
        if cell == e.goal
            key = (steps, unknown, first_exit)
            counts[key] = 1 + get(counts, key, 0)
            return
        end
        sum(abs, cell .- e.goal) + steps > e.remaining && return
        for (i, delta) in enumerate(deltas)
            next = cell .+ delta
            (min(next...) <= 0 || next in seen || !get(e.passable, next, true)) && continue
            push!(seen, next)
            visit(next, steps+1, unknown + !haskey(e.passable, next), steps == 0 ? i : first_exit)
            delete!(seen, next)
        end
    end
    visit(e.position, 0, 0, 0)
    out = NamedTuple[]
    for (steps, unknown, i) in sort!(collect(keys(counts)); by=k -> (k[1], k[2], -counts[k], k[3]))
        isempty(out) || unknown < last(out).unknown || continue
        push!(out, (; steps, unknown, direction=dirs[i], routes=counts[(steps, unknown, i)]))
    end
    return out
end

@testset "Forward enumeration agrees on every small layout after deviations" begin
    cells = [(x,y) for x in 1:3 for y in 1:3 if (x,y) ∉ ((1,1),(3,3))]
    for mask in 0:127
        walls = [p for (i,p) in enumerate(cells) if !iszero(mask & (1 << (i-1)))]
        spec = GridWorldSpec(; id="corners", width=3, height=3, start=(1,1), goal=(3,3),
                             max_actions=8, walls)
        env, e = GridWorldEnvironment(spec), explorer(spec)
        for direction in ("south","east","east","north")
            f = plan_gridworld_tradeoff(e)
            @test f.options == enumerate_options(e)
            @test isempty(f.options) == isnothing(f.action)
            update_gridworld_explorer!(e, step_agent_environment!(env, AgentEnvironmentAction("move", direction)))
        end
    end
end

@testset "Paired replays show both a recovery and a lost success" begin
    wall, open, gain, loss = Demo.evaluate()
    @test wall.views == open.views && length(wall.views) == 7
    @test first(wall.tradeoff[2].frames) == first(open.tradeoff[2].frames)
    @test wall.detour.status === :insufficient_budget && wall.tradeoff[2].status === :succeeded
    @test open.detour.total == 6 && open.tradeoff[2].total == 10
    @test gain.detour.status === :attempt_limit && gain.tradeoff[2].status === :succeeded
    @test loss.detour.status === :succeeded && loss.tradeoff[2].status === :attempt_limit
    @test !occursin(r"walls|sha256", JSON3.write((wall, open, gain, loss)))
    io = IOBuffer()
    Demo.main(["--html"]; io)
    html = String(take!(io))
    @test occursin("<!doctype html>", html) && !occursin("__TRADEOFF_DATA__", html)
    @test_throws ArgumentError Demo.main(["--oops"]; io=devnull)
end
end
