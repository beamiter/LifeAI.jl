module Chapter229Scout
using LifeAI, Test, JSON3
const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
include(joinpath(ROOT, "scripts", "compare_gridworld_scout.jl"))
const Demo = GridWorldScout
const DELTAS = ((0,-1),(1,0),(0,1),(-1,0))
scouting(f) = get(f, :method, nothing) === :scout
scouts(r) = [f for a in r.attempts for f in a.frames if scouting(f)]

# An independent forward BFS. Removing any reported target must remove
# every optimistic route of the reported length from the restart position.
function reaches(e, start, dest, limit; removed=nothing, confirmed=false)
    queue = [(start, 0)]
    seen = Set([start])
    for (cell, steps) in queue
        cell == dest && return true
        steps >= limit && continue
        for delta in DELTAS
            next = cell .+ delta
            (min(next...) <= 0 || next in seen || next == removed) && continue
            get(e.passable, next, !confirmed) || continue
            push!(seen, next)
            push!(queue, (next, steps + 1))
        end
    end
    return false
end

@testset "Only scout compulsory unknown cells after the goal is out of reach" begin
    spec = Demo.sample(2280818,2442)
    original = run_gridworld_retries(spec; strategy=:detour)
    off = run_gridworld_retries(spec; strategy=:detour, scout_steps=0)
    @test [a.frames for a in original.attempts] == [a.frames for a in off.attempts]
    @test !original.success && original.verified_outcomes == 29
    short = run_gridworld_retries(spec; strategy=:detour, scout_steps=3)
    @test isempty(scouts(short)) && !short.success
    r = run_gridworld_retries(spec; strategy=:detour, scout_steps=4)
    @test r.success && r.verified_outcomes == 42
    @test [f.scout.distance for f in scouts(r)] == [4,3,2,1]
    @test [f.scout.allowance for f in scouts(r)] == [4,3,2,1]
    @test isempty(filter(scouting, last(r.attempts).frames))
    before = first(original.attempts)
    a = first(r.attempts)
    @test a.path[1:length(before.path)] == before.path
    @test a.frames[1:length(before.frames)-1] == before.frames[1:end-1]
    @test a.path[end] == (7,4) && a.verified_outcomes == 15
    e = GridWorldExplorer(observe_agent_environment(GridWorldEnvironment(spec)); spec_sha256=spec.sha256)
    for (f,t) in zip(a.frames,a.transitions)
        if scouting(f)
            s = f.scout
            @test f.status === :ready && f.lower_bound > f.remaining_actions > s.distance
            @test s.via == (7,4) && only(s.probes).cell == (8,4)
            @test t.accepted && f.action.value == t.action.value
            @test reaches(e, e.position, s.via, s.distance; confirmed=true)
            @test !reaches(e, e.position, s.via, s.distance-1; confirmed=true)
            @test reaches(e, spec.start, spec.goal, s.restart_steps)
            @test !reaches(e, spec.start, spec.goal, s.restart_steps-1)
            for p in s.probes
                @test !haskey(e.passable, p.cell)
                @test 2*s.distance < p.restart_distance
                @test !reaches(e, spec.start, spec.goal, s.restart_steps; removed=p.cell)
            end
        end
        update_gridworld_explorer!(e, t)
    end
    @test e.passable[(8,4)] === false
    @test all(t -> verify_safe_adapter_audit(t.audit).verified_outcomes == length(t.path)-1 <= 18, r.attempts)
    @test any(v -> v.position == (7,4) && v.attempt == 1 && v.source_step == 15, r.views)
end

@testset "Scout limits and policy changes apply at the correct attempt" begin
    spec = Demo.sample(2280818,2442)
    for strategy in (:frontier, :tradeoff, :detour)
        base = run_gridworld_retries(spec; strategy, max_attempts=1)
        last_try = run_gridworld_retries(spec; strategy, max_attempts=1, scout_steps=typemax(Int))
        @test isempty(scouts(last_try)) && last_try.verified_outcomes == base.verified_outcomes
        @test only(base.attempts).frames == only(last_try.attempts).frames
    end
    for value in (-1, true, 1.0, big(typemax(Int))+1)
        @test_throws ArgumentError run_gridworld_retries(spec; scout_steps=value)
    end
    @test_throws ArgumentError run_gridworld_retries(spec; retry_strategy=:bad)
    @test_throws ArgumentError run_gridworld_retries(spec; retry_strategy=:detour, unknown_cost=1)
    for (first_policy, retry) in ((:detour,:tradeoff), (:tradeoff,:detour))
        opts = (; strategy=first_policy, retry_strategy=retry, unknown_cost=1)
        once = run_gridworld_retries(spec; opts..., max_attempts=1)
        r = run_gridworld_retries(spec; opts...)
        @test once.restart_plan == first(r.attempts[2].frames)
        @test first(only(once.attempts).frames).method === first_policy
        @test once.restart_plan.method === retry
        @test (retry === :tradeoff ? once.restart_plan : first(only(once.attempts).frames)).unknown_cost == 1
    end
    for (seed, n) in ((2280818,1631), (2280818,2493), (2280819,1477), (2280819,1742))
        example = Demo.sample(seed,n)
        base = run_gridworld_retries(example; strategy=:tradeoff, scout_steps=18)
        mixed = run_gridworld_retries(example; strategy=:tradeoff, retry_strategy=:detour, scout_steps=18)
        @test !base.success && mixed.success
        @test first(base.attempts).path == first(mixed.attempts).path
    end
    counter = Demo.sample(2290820,1086)
    @test run_gridworld_retries(counter; strategy=:tradeoff, scout_steps=18).success
    @test !run_gridworld_retries(counter; strategy=:tradeoff, retry_strategy=:detour, scout_steps=18).success
end

@testset "Replay includes saved retries, extra attempts and mixed outcomes" begin
    rows = Demo.evaluate()
    @test length(rows) == 6 && all(r -> length(r.runs)==18, rows)
    @test !occursin(r"walls|sha256", JSON3.write(rows))
    for row in rows, run in row.runs
        @test count(f -> !isnothing(f.direction), run.frames) == run.total
        @test all(f -> isnothing(f.scout) ||
            (f.attempt < 3 && f.remaining_actions > 1 && f.direction in f.legal), run.frames)
        for i in 1:3
            @test count(f -> f.attempt == i && !isnothing(f.scout), run.frames) <= run.cap
        end
    end
    io = IOBuffer()
    Demo.main(["--html"]; io)
    html = String(take!(io))
    @test occursin("<!doctype html>", html) && !occursin("__SCOUT_DATA__", html)
    @test_throws ArgumentError Demo.main(["--other"]; io=devnull)
end
end
