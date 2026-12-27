module Chapter221Exploration
using Test, LifeAI, JSON3

const ROOT = joinpath(@__DIR__, "..", "..", "..", "..")
include(joinpath(ROOT, "scripts", "explore_gridworld.jl"))
include(joinpath(ROOT, "benchmarks", "gridworld_exploration.jl"))
const Demo = GridWorldExploration
explorer(env) = GridWorldExplorer(observe_agent_environment(env); spec_sha256=env.spec.sha256)

@testset "Exploration only reacts to a hidden dead end when it becomes visible" begin
    direct, detour = Demo.explore(Demo.fork(; detour=false)), Demo.explore(Demo.fork())
    @test direct.status === detour.status === :succeeded
    @test direct.actions == 6 && detour.actions == 10
    @test direct.verified_outcomes == 6 && detour.verified_outcomes == 10
    for i in 1:2
        a, b = direct.frames[i], detour.frames[i]
        @test a.state_sha256 != b.state_sha256
        @test a.legal_actions == b.legal_actions
        @test a.direction == b.direction
        @test a.frontier == b.frontier
        @test a.lower_bound == b.lower_bound
    end
    @test direct.frames[3].direction == "east"
    @test detour.frames[3].direction == "west"
    @test detour.frames[3].frontier == (1, 3)
    @test detour.frames[3].lower_bound == 8
    @test last(detour.frames).lower_bound == 0
    @test last(detour.frames).visited_cells == 9
    @test Demo.explore(Demo.fork(; budget=10)).status === :succeeded
    tight = Demo.explore(Demo.fork(; budget=8))
    @test tight.status === :insufficient_budget
    @test tight.actions == tight.verified_outcomes == 2
    @test last(tight.frames).lower_bound > last(tight.frames).remaining_actions == 6
    @test isnothing(last(tight.frames).direction)
end

@testset "Exploration handles blocked moves, deviations, exhaustion and invalid histories" begin
    env = GridWorldEnvironment(Demo.fork())
    agent = explorer(env)
    initial = observe_agent_environment(env)
    @test_throws ArgumentError GridWorldExplorer(initial; spec_sha256=repeat("0", 64))
    @test_throws ArgumentError GridWorldExplorer(initial; spec_sha256="invalid")
    first_plan = plan_gridworld_exploration(agent)
    @test first_plan.action.value == "north"
    @test first_plan == plan_gridworld_exploration(agent)
    blocked = step_agent_environment!(env, AgentEnvironmentAction("move", "east"))
    @test !blocked.accepted
    @test_throws ArgumentError explorer(env)
    deviation = step_agent_environment!(env, AgentEnvironmentAction("move", "south"))
    @test_throws ArgumentError update_gridworld_explorer!(agent, deviation)
    @test update_gridworld_explorer!(agent, blocked) === agent
    @test_throws ArgumentError update_gridworld_explorer!(agent, blocked)
    @test plan_gridworld_exploration(agent).remaining_actions == first_plan.remaining_actions - 1
    @test plan_gridworld_exploration(agent).position == first_plan.position
    @test plan_gridworld_exploration(agent).visited_cells == 1
    before = deepcopy(agent.passable)
    for bad in (AgentEnvironmentTransition(deviation.step, deviation.action, true, "moved",
                    deviation.before_state_sha256, deviation.after_state_sha256,
                    deviation.observation, repeat("0", 64)),
                AgentEnvironmentTransition(deviation.step, blocked.action, true, "moved",
                    deviation.before_state_sha256, deviation.after_state_sha256,
                    deviation.observation, deviation.sha256))
        @test_throws ArgumentError update_gridworld_explorer!(agent, bad)
        @test agent.passable == before && agent.observation == blocked.observation
    end
    # Even internally consistent digests must not let a later view turn
    # the cell we just came from into a wall.
    obs = deviation.observation
    payload = JSON3.read(obs.rendered, Dict{String,Any})
    filter!(!=("north"), payload["legal_actions"])
    rendered = String(JSON3.write(payload))
    altered = AgentEnvironmentObservation(obs.task_id, obs.step, obs.terminal, obs.success,
        obs.state_sha256, rendered, LifeAI._sha256_hex(rendered))
    args = (deviation.step, deviation.action, deviation.accepted, deviation.reason,
            deviation.before_state_sha256, deviation.after_state_sha256, altered)
    digest = LifeAI._sha256_hex(String(JSON3.write(LifeAI._gridworld_transition_payload(args...))))
    @test_throws ArgumentError update_gridworld_explorer!(agent, AgentEnvironmentTransition(args..., digest))
    @test agent.passable == before && agent.observation == blocked.observation
    update_gridworld_explorer!(agent, deviation)
    @test plan_gridworld_exploration(agent).action.value == "east"
    env = GridWorldEnvironment(Demo.fork(; budget=1))
    agent = explorer(env)
    @test plan_gridworld_exploration(agent).status === :insufficient_budget
    final = step_agent_environment!(env, AgentEnvironmentAction("move", "north"))
    update_gridworld_explorer!(agent, final)
    @test plan_gridworld_exploration(agent).status === :exhausted
    @test isnothing(plan_gridworld_exploration(agent).action)
    @test_throws ArgumentError update_gridworld_explorer!(agent, final)
    isolated = GridWorldSpec(; id="isolated", width=3, height=1, start=(1,1), goal=(3,1),
                             walls=[(2,1)], max_actions=10)
    plan = plan_gridworld_exploration(explorer(GridWorldEnvironment(isolated)))
    @test plan.status === :unreachable
    @test isnothing(plan.action) && isnothing(plan.frontier) && isnothing(plan.lower_bound)
end

@testset "All 128 wall layouts between opposite corners of a 3 by 3 grid" begin
    sweep = GridWorldExplorationBenchmark.sweep(; corners_only=true)
    @test sweep.total == 128
    @test sweep.reachable == 51
    @test sweep.unreachable == 77
    @test sweep.checked_actions > sweep.steps >= sweep.shortest
end

function output(args)
    io = IOBuffer()
    Demo.main(args; io)
    return String(take!(io))
end

@testset "Chapter 40 exploration audit and offline player" begin
    report = JSON3.read(output(["--json"]))
    @test report.successes == report.total == 8
    @test report.verified_outcomes == 44
    for row in report.trials
        @test row.status == "succeeded" && row.actions == row.verified_outcomes
        @test all(f -> f.direction in f.legal_actions, row.frames[1:end-1])
        @test last(row.frames).position == row.goal
        @test isnothing(last(row.frames).direction)
        @test length(row.frames) == row.actions + 1
    end
    @test length(report.examples) == 3
    partition = last(report.examples)
    @test partition.status == "unreachable"
    @test last(partition.frames).visited_cells == 6
    @test isnothing(last(partition.frames).lower_bound)
    @test partition.verified_outcomes == partition.actions < 16
    @test occursin("8/8 reached goal", output(String[]))
    @test occursin("--json", output(["--help"]))
    @test_throws ArgumentError output(["--json", "--html"])
    @test_throws ArgumentError output(["--unknown"])
    html = output(["--html"])
    @test occursin("fork/12", html)
    @test !occursin("__EXPLORATION_DATA__", html)
    @test !occursin(r"(?:src|href)\s*=|@import|https?://"i, html)
end
end
