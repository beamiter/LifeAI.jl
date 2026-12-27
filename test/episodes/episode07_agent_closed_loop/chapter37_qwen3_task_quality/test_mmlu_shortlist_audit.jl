module Chapter37MMLUShortlistAudit
using Test
using JSON3
using LifeAI: MMLU_LETTERS, plan_continuation_shortlist_audit, continuation_shortlist_budget

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "mmlu_shortlist_audit.jl"))

function output(args)
    io = IOBuffer()
    MMLUShortlistAudit.main(args; io)
    return String(take!(io))
end

read_summary(args) = JSON3.read(output([args; "--json"]))
decisions(args) = JSON3.read.(split(chomp(output([args; "--jsonl"])), '\n'))

@testset "Shortlist review on a separate fifth of MMLU" begin
    report = read_summary(String[])
    (; fit, audit, policy, shortlist_audit, before, evaluation) = report
    a = shortlist_audit
    @test fit.count == audit.count == policy.count == a.count == evaluation.count == 40
    @test audit.status == "above_limit" && policy.calibration_count == 40
    @test policy.rank == 37 && policy.threshold ≈ 4.626243635059211
    @test a.max_miss == 0.1 && a.confidence == 0.95
    @test a.shortlisted == 13 && a.misses == 1 && a.miss_rate == 1/13
    @test a.upper_miss ≈ 0.31633976476272974
    @test !a.passed && a.status == "above_limit"
    @test before.shortlisted == 14 && before.shortlist_hits == 12 && before.reviewed == 26
    @test evaluation.answered == before.answered == evaluation.shortlisted == 0
    @test evaluation.reviewed == 40 && isnothing(evaluation.shortlist_coverage)
    @test !haskey(before, :results) && !haskey(evaluation, :results)
    rows = decisions(String[])
    @test length(rows) == length(unique(r.id for r in rows)) == 40
    @test all(r -> parse(Int, last(split(r.id, '/'))) % 5 == 4, rows)
    @test all(r -> length(r) == 4 && all(k -> haskey(r, k), (:id, :action, :reason, :choices)), rows)
    @test all(r -> r.action == "review" && isempty(r.choices), rows)
    @test count(r -> r.reason == "shortlist_rejected", rows) == 14

    # Check both sides of the audit bound without changing the earlier policy.
    passed = read_summary(["--max-miss", "0.32"])
    @test passed.shortlist_audit.passed && passed.shortlist_audit.status == "passed"
    @test passed.evaluation.shortlisted == 14 && passed.evaluation.shortlist_hits == 12
    @test passed.evaluation.shortlist_coverage == 12/14
    @test passed.policy.threshold == policy.threshold
    @test !read_summary(["--max-miss", "0.31"]).shortlist_audit.passed
    full = read_summary(["--coverage", "1", "--max-miss", "1"])
    @test isnothing(full.policy.threshold) && full.policy.rank == 41
    @test full.shortlist_audit.status == "no_shortlists" && !full.shortlist_audit.passed
    @test isnothing(full.shortlist_audit.upper_miss) && isnothing(full.shortlist_audit.miss_rate)
    @test full.before.reviewed == full.evaluation.reviewed == 40
end

@testset "A previous audit supplies pre-veto display counts only" begin
    a = MMLUShortlistAudit.evaluate(; max_miss=0.2, shortlist_confidence=0.9).audit
    @test !a.passed && a.shortlisted == 13
    @test plan_continuation_shortlist_audit(1, a) ==
        plan_continuation_shortlist_audit(1, 13, 40; max_miss=0.2, confidence=0.9)
    @test plan_continuation_shortlist_audit(1, a; max_miss=0.1, confidence=0.95).questions == 264
    @test continuation_shortlist_budget(264, a) ==
        continuation_shortlist_budget(264, 13, 40; max_miss=0.2, confidence=0.9)
    @test continuation_shortlist_budget(264, a; max_miss=0.1, confidence=0.95).miss_budget == 1
end

@testset "Every group serves once as the final holdout" begin
    groups = MMLUShortlistAudit.split_items(())
    record(x) = (; x.id, x.prompt_sha256, protocol="mmlu_loglikelihood",
                   expected=MMLU_LETTERS[x.target], detail=(; logprobs=x.scores))
    mktempdir() do dir
        files = map(1:5) do i
            path = joinpath(dir, "group$i.jsonl")
            write(path, join(JSON3.write.(record.(groups[i])), '\n'), "\n")
            path
        end
        ids = String[]
        counts = map(0:4) do k
            result = MMLUShortlistAudit.evaluate(circshift(files, -k)...)
            append!(ids, result.ids)
            (; audit, before, evaluation) = result
            @test !audit.passed && audit.status === :above_limit
            @test evaluation.reviewed == evaluation.count == 40
            @test count(r -> r.reason === :shortlist_rejected, evaluation.results) == before.shortlisted
            (audit.misses, audit.shortlisted, before.shortlist_hits, before.shortlisted)
        end
        @test length(ids) == 200 && allunique(ids)
        @test counts == [(1, 13, 12, 14), (2, 19, 15, 21), (4, 15, 11, 14),
                         (3, 10, 6, 8), (3, 10, 12, 13)]
    end
end

@testset "Only shortlisted audit rows count and only final choices are exported" begin
    mktempdir() do dir
        files = joinpath.(dir, ["margin", "audit", "sets", "shortlists", "test"])
        train, audit, sets, shortlists, test = files
        item(n, scores=[-6, -6, -3, -1], expected="D") = (;
            id="q$n", expected, protocol="mmlu_loglikelihood",
            prompt_sha256=string(n; base=16, pad=64), detail=(; logprobs=scores))
        save(file, rows...) = write(file, join(JSON3.write.(rows), '\n'), "\n")
        pair(n, label="B") = item(n, [-6, -2, -6, -1], label)
        tie(n) = item(n, [-1, -1, -1, -1])
        save(train, item(10))
        save(audit, (item(i) for i in 20:30)...)
        save(sets, pair(40))
        save(shortlists, item(50), pair(51), tie(52))
        save(test, item(60), pair(61), tie(62))
        args = [files; "--coverage"; "0.5"; "--temperature"; "1"; "--max-miss"; "0.5"]
        failed = read_summary(args)
        @test failed.audit.passed && failed.audit.confidence == 0.95
        @test failed.shortlist_audit.count == 3 && failed.shortlist_audit.shortlisted == 1
        @test failed.shortlist_audit.misses == 0 && failed.shortlist_audit.upper_miss == 0.95
        @test failed.evaluation.answered == failed.evaluation.correct == 1
        @test failed.before.shortlisted == 1 && failed.evaluation.shortlisted == 0
        @test failed.evaluation.reviewed == 2
        blocked = decisions(args)
        @test [r.reason for r in blocked] == ["accepted", "shortlist_rejected", "tie"]
        @test [collect(r.choices) for r in blocked] == [["D"], [], []]

        # The answer audit retains its own confidence. One successful shortlist
        # suffices at this artificial equality boundary for the second audit.
        allowed = [args; "--shortlist-confidence"; "0.5"]
        passed = read_summary(allowed)
        @test passed.audit.confidence == 0.95 && passed.shortlist_audit.confidence == 0.5
        @test passed.shortlist_audit.passed && passed.shortlist_audit.upper_miss == 0.5
        rows = decisions(allowed)
        @test [r.action for r in rows] == ["answer", "shortlist", "review"]
        @test [collect(r.choices) for r in rows] == [["D"], ["B", "D"], []]
        @test passed.evaluation.shortlist_hits == 1
        emitted = output([allowed; "--jsonl"])
        save(test, item(60), pair(61, "C"), tie(62))
        @test output([allowed; "--jsonl"]) == emitted
        @test read_summary(allowed).evaluation.shortlist_hits == 0

        save(shortlists, item(50), pair(51, "C"), tie(52))
        @test read_summary(allowed).shortlist_audit.misses == 1
        @test output([allowed; "--jsonl"]) == output([args; "--jsonl"])
        save(shortlists, item(50), tie(52))
        none = read_summary(allowed)
        @test none.shortlist_audit.status == "no_shortlists"
        @test none.before.shortlisted == 1 && none.evaluation.shortlisted == 0
        @test none.evaluation.answered == 1 && isempty(decisions(allowed)[2].choices)
        save(sets, item(40))
        uncalibrated = read_summary(allowed)
        @test uncalibrated.policy.calibration_count == 0
        @test isnothing(uncalibrated.policy.rank) && isnothing(uncalibrated.policy.threshold)
        @test uncalibrated.shortlist_audit.status == "no_shortlists"
        @test uncalibrated.evaluation.answered == 1 && uncalibrated.before.shortlisted == 0
        save(test, merge(pair(60), (; id="<b>private-id</b>")))
        @test !occursin("private-id", output([allowed; "--html"]))

        for (i, path) in enumerate(files)
            save(path, item(9 + i))
        end
        for (i, path) in enumerate(files)
            row = item(9 + i)
            for j in 1:(i - 1)
                other = item(9 + j)
                for overlap in ((; id=other.id), (; prompt_sha256=uppercase(other.prompt_sha256)))
                    save(path, merge(row, overlap))
                    @test_throws ArgumentError output(files)
                end
            end
            save(path, merge(row, (; prompt_sha256=nothing)))
            @test_throws ArgumentError output(files)
            write(path, "")
            @test_throws ArgumentError output(files)
            save(path, row)
        end
    end
end

@testset "Shortlist audit CLI options and reporting" begin
    @test occursin("Shortlist audit above_limit", output(String[]))
    html = output(["--html"])
    @test startswith(html, "<!doctype html>") && occursin("lang=\"zh-CN\"", html)
    @test all(s -> occursin(s, html), ("暂不展示候选", "12 / 14", "2 份漏掉", "40 道题需要人工判断"))
    @test !occursin(r"<script\b|\son\w+\s*=|javascript:|@import\b|(?:href|src)\s*=|url\("i, html)
    @test occursin("候选审核通过", output(["--max-miss", "0.32", "--html"]))
    @test occursin("无法估计遗漏率", output(["--coverage", "1", "--html"]))
    for flag in ("--max-miss", "--shortlist-confidence")
        @test_throws ArgumentError MMLUShortlistAudit.MMLUTriage.main([flag, "0.2"]; io=IOBuffer())
    end
    @test output(["-h"]) == output(["--help"])
    @test occursin("--shortlist-confidence", output(["--help"]))
    for args in (["a"], ["a", "b", "c", "d"], ["a", "b", "c", "d", "e", "f"],
                 ["--json", "--jsonl"], ["--html", "--json"], ["--html", "--html"], ["--bad"])
        @test_throws ArgumentError output(args)
    end
    for key in ("--max-risk", "--confidence", "--coverage", "--temperature",
                "--max-miss", "--shortlist-confidence")
        @test_throws ArgumentError output([key])
        @test_throws ArgumentError output([key, "0.7", key, "0.8"])
        for bad in ("NaN", "Inf", "-1", "oops")
            @test_throws ArgumentError output([key, bad])
        end
    end
    for args in (["--max-miss", "1.1"], ["--shortlist-confidence", "0"],
                 ["--shortlist-confidence", "1"], ["--temperature", "0"], ["--coverage", "0"],
                 ["--coverage", "1.1"], ["--max-risk", "1.1"], ["--confidence", "1"])
        @test_throws ArgumentError output(args)
    end
end
end
