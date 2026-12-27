module Chapter37MMLUTriage
using Test
using JSON3
using LifeAI: MMLU_LETTERS, continuation_prediction_set

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "mmlu_triage.jl"))

function output(args)
    io = IOBuffer()
    MMLUTriage.main(args; io)
    return String(take!(io))
end

predictions(args) = JSON3.read.(split(chomp(output([args; "--jsonl"])), '\n'))

@testset "Four disjoint samples on the frozen MMLU scores" begin
    summary = JSON3.read(output(["--json"]))
    (; fit, audit, policy, evaluation) = summary
    @test fit.count == audit.count == policy.count == policy.calibration_count == 40
    @test fit.max_risk == 0.25 && fit.min_margin ≈ 2.346378207206726
    @test audit.status == "above_limit" && audit.answered == audit.errors == 6
    @test policy.rank == 37 && policy.coverage == 0.9 && policy.temperature == 1
    @test policy.threshold ≈ 4.626243635059211
    @test evaluation.count == 80 && evaluation.answered == 0 && isnothing(evaluation.risk)
    @test evaluation.shortlisted == 27 && evaluation.shortlist_hits == 24
    @test evaluation.shortlist_coverage == 24/27
    @test evaluation.mean_shortlist_size ≈ (6*2 + 21*3)/27
    @test evaluation.reviewed == 53
    @test !haskey(evaluation, :results) && !haskey(fit, :points)
    rows = predictions(String[])
    @test length(rows) == length(unique(r.id for r in rows)) == 80
    @test all(r -> parse(Int, last(split(r.id, '/'))) % 5 in (3, 4), rows)
    @test all(r -> length(r) == 4 && all(k -> haskey(r, k), (:id, :action, :reason, :choices)), rows)
    @test count(r -> r.reason == "audit_rejected", rows) == 8
    @test count(r -> r.action == "shortlist" && length(r.choices) == 2, rows) == 6
    @test count(r -> r.action == "shortlist" && length(r.choices) == 3, rows) == 21
    @test count(r -> r.action == "review" && isempty(r.choices), rows) == 53
    @test all(r -> issorted(r.choices) && allunique(r.choices), rows)
    text = output(String[])
    @test occursin("Answered 0", text) && occursin("Shortlisted 27", text) && occursin("53", text)
end

@testset "MMLU shortlists across five rotations of the four input files" begin
    items = MMLUTriage.Replay.frozen_items()
    groups = MMLUTriage.question_groups(items, 5)
    record(x) = (; x.id, x.prompt_sha256, protocol="mmlu_loglikelihood",
                   expected=MMLU_LETTERS[x.target], detail=(; logprobs=x.scores))
    history = Dict(x.id => Vector{Int}[] for x in items)
    mktempdir() do dir
        files = joinpath.(dir, ["margin", "audit", "sets", "test"])
        counts = map(0:4) do k
            # Each question is held out twice. Group 4 wraps back to group 0.
            g = mod.(groups .- k, 5)
            parts = (items[g .== 0], items[g .== 1], items[g .== 2], items[g .>= 3])
            for (path, part) in zip(files, parts)
                write(path, join(JSON3.write.(record.(part)), '\n'), "\n")
            end
            (; policy, evaluation, ids) = MMLUTriage.evaluate(files...)
            q = evaluation
            @test !policy.audit.passed && q.answered == 0 && q.count == 80
            reports, targets = MMLUTriage.Replay.score_inputs(parts[4])
            raw = continuation_prediction_set(policy.calibration, reports)
            hits = count(i -> targets[i] in raw[i].indices, eachindex(targets))
            for (id, r) in zip(ids, q.results)
                push!(history[id], r.indices)
            end
            (hits, q.shortlisted, q.shortlist_hits)
        end
        @test counts == [(75, 27, 24), (70, 40, 32), (73, 29, 22), (75, 18, 13), (76, 23, 19)]
    end
    @test length(history) == 200 && all(p -> length(p) == 2, values(history))
    shown = [count(!isempty, pair) for pair in values(history)]
    @test [count(==(i), shown) for i in 0:2] == [121, 21, 58]
    @test count(p -> !isempty(p[1]) && p[1] == p[2], values(history)) == 52
end

@testset "Answer, shortlist and manual review with independent files" begin
    mktempdir() do dir
        files = joinpath.(dir, ["margin", "audit", "sets", "test"])
        train, audit, sets, test = files
        item(n, scores=[-6, -6, -3, -1], expected="D") = (;
            id="q$n", expected, protocol="mmlu_loglikelihood",
            prompt_sha256=string(n; base=16, pad=64), detail=(; logprobs=scores))
        save(file, rows...) = write(file, join(JSON3.write.(rows), '\n'), "\n")
        save(train, item(10))
        save(audit, (item(i) for i in 20:30)...)
        # Only the second question reaches set calibration. The correct label
        # B ranks below D, and the shortlist must be in input order.
        save(sets, item(40), item(41, [-6, -2, -6, -1], "B"))
        hit = item(51, [-6, -2, -6, -1], "B")
        singleton = item(52, [-7, -7, -2.5, -1])
        tie = item(53, [-1, -1, -1, -1])
        save(test, item(50), hit, singleton, tie)
        args = [files; "--coverage"; "0.5"; "--temperature"; "1"]
        summary = JSON3.read(output([args; "--json"]))
        @test summary.audit.passed
        @test summary.policy.count == 2 && summary.policy.calibration_count == 1
        @test summary.evaluation.answered == summary.evaluation.correct == 1
        @test summary.evaluation.shortlisted == summary.evaluation.shortlist_hits == 1
        @test summary.evaluation.reviewed == 2
        rows = predictions(args)
        @test [r.id for r in rows] == ["q50", "q51", "q52", "q53"]
        @test [r.action for r in rows] == ["answer", "shortlist", "review", "review"]
        @test [r.reason for r in rows] == ["accepted", "low_margin", "low_margin", "tie"]
        @test [collect(r.choices) for r in rows] == [["D"], ["B", "D"], [], []]
        before = output([args; "--jsonl"])
        save(test, item(50), merge(hit, (; expected="C")), singleton, tie)
        @test output([args; "--jsonl"]) == before
        @test JSON3.read(output([args; "--json"])).evaluation.shortlist_hits == 0

        unlimited = JSON3.read(output([files; "--coverage"; "1"; "--json"]))
        @test unlimited.policy.rank == 2 && isnothing(unlimited.policy.threshold)
        @test unlimited.evaluation.shortlisted == 0 && unlimited.evaluation.reviewed == 3
        save(sets, item(40))
        none = JSON3.read(output([args; "--json"]))
        @test none.policy.calibration_count == 0 && isnothing(none.policy.rank)
        @test isnothing(none.policy.threshold) && isnothing(none.evaluation.shortlist_coverage)
        @test none.evaluation.reviewed == 3 && isnothing(none.evaluation.mean_shortlist_size)
        save(test, merge(hit, (; id="<b>private-id</b>")))
        @test !occursin("private-id", output([args; "--html"]))

        # Every pair of stages must be disjoint, including set calibration.
        for (i, path) in enumerate(files)
            save(path, item(9 + i))
        end
        for i in 1:4
            row = item(9 + i)
            for j in 1:(i - 1)
                other = item(9 + j)
                for overlap in ((; id=other.id), (; prompt_sha256=uppercase(other.prompt_sha256)))
                    save(files[i], merge(row, overlap))
                    @test_throws ArgumentError output(files)
                end
            end
            save(files[i], merge(row, (; prompt_sha256=nothing)))
            @test_throws ArgumentError output(files)
            write(files[i], "")
            @test_throws ArgumentError output(files)
            save(files[i], row)
        end
    end
end

@testset "Triage CLI options and standalone report" begin
    html = output(["--html"])
    @test startswith(strip(html), "<!doctype html>") && occursin("lang=\"zh-CN\"", html)
    @test all(t -> occursin(t, html), ("自动作答", "候选", "人工复核", "24 / 27"))
    @test !occursin(r"<script\b|\son\w+\s*=|javascript:|@import\b|\b(?:href|src)\s*=|url\("i, html)
    @test output(["-h"]) == output(["--help"])
    @test occursin("prompt_sha256", output(["-h"]))
    for args in (["a"], ["a", "b", "c"], ["a", "b", "c", "d", "e"], ["--html", "--json"],
                 ["--json", "--jsonl"], ["--jsonl", "--html"], ["--jsonl", "--jsonl"], ["--bad"])
        @test_throws ArgumentError output(args)
    end
    for key in ("--max-risk", "--confidence", "--coverage", "--temperature")
        @test_throws ArgumentError output([key])
        @test_throws ArgumentError output([key, "0.7", key, "0.8"])
        for bad in ("NaN", "Inf", "-1", "oops")
            @test_throws ArgumentError output([key, bad])
        end
    end
    for args in (["--temperature", "0"], ["--confidence", "0"], ["--confidence", "1"],
                 ["--coverage", "0"], ["--coverage", "1.1"], ["--max-risk", "1.1"])
        @test_throws ArgumentError output(args)
    end
end
end
