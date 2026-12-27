module Chapter220MemoryRoutes
using Test, JSON3, LifeAI

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "replay_gridworld_memory_routes.jl"))
const Routes = GridWorldMemoryRoutes

function output(args)
    io = IOBuffer()
    Routes.main(args; io)
    return String(take!(io))
end

@testset "Reconstruct all retrieved Chapter 42 actions and replay verified routes" begin
    report = Routes.evaluate()
    @test report.original_successes == 7 && report.successes == report.total == 8
    @test report.verified_outcomes == 44
    for row in report.results
        @test row.verified_outcomes == row.actions == length(row.plan.steps)
        @test first(row.path) == row.start && last(row.path) == row.goal
        @test all(p -> !(p in row.walls), row.path)
        @test all(s -> !isnothing(s.memory_id) && !s.reversed, row.plan.steps)
        @test length(row.checkpoints) == row.original_actions + 1
        @test row.checkpoints[1].status === :ready
        if row.original_success
            @test isnothing(row.first_infeasible)
            @test last(row.checkpoints).status === :succeeded
        end
    end
    row = last(report.results)
    @test row.task == "grid/08" && !row.original_success
    @test row.first_infeasible == 13 && row.original_blocked == 12
    @test [p.status for p in row.checkpoints] ==
          [fill(:ready, 13); fill(:insufficient_budget, 3); :exhausted]
    @test all(p -> p.position == (1, 5) && p.required_steps == 4, row.checkpoints[5:end])
    io = IOBuffer()
    Routes.write_html(io, report)
    html = String(take!(io))
    @test count("<svg ", html) == count("<article>", html) == 8
    @test occursin("原轨迹走完第 12 步", html)
    @test !occursin(r"<script\b|\son\w+\s*=|javascript:|@import\b|(?:href|src)\s*=|url\("i, html)
end

@testset "Replan at the last feasible checkpoint and refuse an incomplete route" begin
    args = ["--task", "grid/08", "--after"]
    recovered = only(JSON3.read(output([args; "12"; "--json"])).results)
    @test recovered.success && recovered.plan.status == "ready"
    @test recovered.plan.remaining_actions == recovered.plan.required_steps == 4
    @test [s.direction for s in recovered.plan.steps] == fill("north", 4)
    @test recovered.verified_outcomes == recovered.actions == 16
    missed = only(Routes.evaluate(; task="grid/08", after=13).results)
    @test !missed.success && missed.plan.status === :insufficient_budget
    @test missed.verified_outcomes == missed.actions == 13
    @test missed.plan.remaining_actions == 3 && isempty(missed.plan.steps)
    @test occursin("剩余步数不足", output([args; "13"; "--html"]))
    @test occursin("north north north north", output([args; "12"]))
    @test occursin("--after", output(["--help"]))
    for invalid in (["--task", "grid/09"], ["--after", "1"], [args; "-1"], [args; "17"],
                    [args; "bad"], [args; "1"; "--after"; "2"], ["--html", "--json"],
                    ["--unknown"], ["--task"], ["--task", "grid/01", "--task", "grid/08"])
        @test_throws ArgumentError output(invalid)
    end
end

@testset "History is recomputed before checkpoint analysis" begin
    task = first(load_gridworld_tasks(Routes.FIXTURE).tasks)
    file = joinpath(Routes.ARCHIVE, "qwen3-8b_environment_memory_trace.jsonl")
    row = only(r for r in JSON3.read.(readlines(file))
               if r.arm == "memory_retrieved" && r.trace.task == task.id)
    mktempdir() do directory
        path = joinpath(directory, "memory.jsonl")
        cp(joinpath(Routes.ARCHIVE, "environment-memory.jsonl"), path)
        chmod(path, 0o600)
        store = load_agent_memory_store(path)
        for mutate in (x -> x["experiment_schema_version"] = true,
                       x -> x["trace"]["schema_version"] = 1,
                       x -> x["trace"]["memory"]["scores"] = Any[],
                       x -> x["trace"]["memory"]["scores"] = ["bad"],
                       x -> x["trace"]["memory"]["scores"] = [1e100],
                       x -> x["trace"]["transitions"][1]["reason"] = "blocked",
                       x -> x["trace"]["memory"]["context_sha256"] = repeat("0", 64),
                       x -> x["trace"]["initial_observation"]["position"]["x"] = 3,
                       x -> x["trace"]["success"] = false)
            modified = JSON3.read(JSON3.write(row), Dict{String,Any})
            mutate(modified)
            @test_throws ErrorException Routes.evaluate_task(task, store, JSON3.read(JSON3.write(modified)), 0)
        end
    end
end
end
