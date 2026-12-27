module Chapter37MMLUMarginAudit
using Test
using JSON3

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "mmlu_margin_audit.jl"))

function output(args)
    io = IOBuffer()
    MMLUMarginAudit.main(args; io)
    return String(take!(io))
end

@testset "Separate calibration, audit and test on the frozen MMLU scores" begin
    q = JSON3.read(output(["--json"]))
    @test q.fit.count == 40 && q.fit.max_risk == 0.25 && q.fit.ranking == "sum"
    @test q.fit.min_margin ≈ 2.346378207206726
    @test q.audit.count == 40 && q.audit.confidence == 0.95
    @test q.audit.answered == q.audit.errors == 6
    @test q.audit.upper_risk == q.audit.risk == 1
    @test q.audit.status == "above_limit" && !q.audit.passed
    @test q.baseline.count == q.evaluation.count == 120
    @test q.baseline.answered == 14 && q.baseline.errors == 6
    @test q.baseline.risk == 6/14 && q.baseline.accuracy == 8/14
    @test q.evaluation.answered == q.evaluation.errors == q.evaluation.correct == 0
    @test isnothing(q.evaluation.risk) && isnothing(q.evaluation.accuracy)
    @test !haskey(q.baseline, :results) && !haskey(q.fit, :points)
    lines = JSON3.read.(split(chomp(output(["--jsonl"])), '\n'))
    @test length(unique(r.id for r in lines)) == 120
    @test all(r -> parse(Int, last(split(r.id, '/'))) % 5 >= 2, lines)
    @test all(r -> isnothing(r.evaluation.prediction) && !r.evaluation.correct, lines)
    @test count(r -> r.evaluation.reason == "audit_rejected", lines) == 14
    @test count(r -> r.baseline.correct, lines) == 8
    text = output(String[])
    @test occursin("above_limit", text) && occursin("14/120", text) && occursin("0/120", text)
end

@testset "Audit uncertainty, input isolation and withheld predictions" begin
    mktempdir() do dir
        train, review, test = joinpath.(dir, ["train", "review", "test"])
        args = [train, review, test]
        save(path, rows...) = write(path, join(JSON3.write.(rows), '\n'), "\n")
        item(n, gap=2, expected="D") = (; id="q$n", expected, protocol="mmlu_loglikelihood",
            prompt_sha256=string(n; base=16, pad=64), detail=(; logprobs=[-5, -4, -1 - gap, -1]))
        a, b, c = item(10), item(11), item(12)
        save(train, a)
        save(review, (item(n) for n in 20:30)...)
        save(test, c, item(13, 3, "B"), item(14, 0), item(15, 1))
        q = JSON3.read(output([args; "--json"]))
        @test q.audit.status == "passed" && q.audit.passed
        @test q.audit.upper_risk ≈ 1 - 0.05^(1/11)
        @test q.baseline == q.evaluation
        @test q.evaluation.answered == 2 && q.evaluation.risk == 0.5
        rows = JSON3.read.(split(chomp(output([args; "--jsonl"])), '\n'))
        @test [r.id for r in rows] == ["q12", "q13", "q14", "q15"]
        @test [r.expected for r in rows] == ["D", "B", "D", "D"]
        @test [r.margin for r in rows] == [2, 3, 0, 1]
        @test [r.evaluation.prediction for r in rows] == ["D", "D", nothing, nothing]
        @test [r.evaluation.reason for r in rows] == ["accepted", "accepted", "tie", "low_margin"]
        @test [r.evaluation.correct for r in rows] == [true, false, false, false]

        save(test, merge(c, (; id="<script>private-test-id</script>")))
        @test !occursin("private-test-id", output([args; "--html"]))
        save(test, c)

        # Ten clean answers fall short at 95% confidence but suffice at 90%.
        save(review, (item(n) for n in 20:29)...)
        @test !JSON3.read(output([args; "--json"])).audit.passed
        @test JSON3.read(output(["--confidence", "0.9", args..., "--json"])).audit.passed
        @test !JSON3.read(output([args; "--max-risk"; "0.1"; "--json"])).audit.passed
        save(review, item(11, 1))
        no_answers = JSON3.read(output([args; "--json"]))
        @test no_answers.audit.status == "no_answers" && !no_answers.audit.passed
        @test isnothing(no_answers.audit.risk) && isnothing(no_answers.audit.upper_risk)
        save(train, item(10, 2, "B"))
        @test JSON3.read(output([args; "--json"])).audit.status == "no_threshold"

        save(train, a)
        save(review, b)
        save(test, c)
        for (path, row) in ((train, a), (review, b), (test, c))
            for bad in (merge(row, (; prompt_sha256=nothing)), merge(row, (; prompt_sha256="bad")),
                        merge(row, (; id=" ")), merge(row, (; expected="E")))
                save(path, bad)
                @test_throws ArgumentError output(args)
            end
            save(path, row, merge(row, (; id="duplicate-prompt")))
            @test_throws ArgumentError output(args)
            save(path, row)
        end
        for (path, row, other) in ((review, b, a), (test, c, a), (test, c, b))
            save(path, merge(row, (; id=other.id)))
            @test_throws ArgumentError output(args)
            save(path, merge(row, (; prompt_sha256=uppercase(other.prompt_sha256))))
            @test_throws ArgumentError output(args)
            save(path, row)
        end
        write(review, "")
        @test_throws ArgumentError output(args)
    end
end

@testset "Offline audit report" begin
    html = output(["--html"])
    @test startswith(strip(html), "<!doctype html>") && occursin("lang=\"zh-CN\"", html)
    @test all(t -> occursin(t, html), ("独立审核", "留出集", "单侧上界"))
    @test all(t -> occursin(t, html), ("未通过", "25%", "100%"))
    @test occursin("14 / 120", html) && occursin("未定义", html)
    @test !occursin(r"<script\b|\son\w+\s*=|javascript:|@import\b"i, html)
    refs = eachmatch(r"""(?:\b(?:href|src|srcset)\s*=\s*|url\(\s*)["']?([^\s"')>]+)"""i, html)
    @test all(m -> startswith(m[1], "#") || startswith(m[1], "data:"), refs)
    @test occursin("--html", output(["--help"]))
    for args in (["--html", "--json"], ["--jsonl", "--html"], ["--html", "--html"])
        @test_throws ArgumentError output(args)
    end
end

@testset "Audit CLI validation" begin
    @test output(["--help"]) == output(["-h"])
    @test occursin("prompt_sha256", output(["--help"]))
    for args in (["a"], ["a", "b"], ["a", "b", "c", "d"], ["--jsonl", "--json"],
                 ["--json", "--json"], ["--unknown"], ["--max-risk"], ["--confidence"],
                 ["--confidence", "0.5", "--confidence", "0.75"], ["--max-risk", "0", "--max-risk", "1"])
        @test_throws ArgumentError output(args)
    end
    for key in ("--max-risk", "--confidence"), bad in ("NaN", "Inf", "-1", "1.1", "abc")
        @test_throws ArgumentError output([key, bad])
    end
    for bad in ("0", "1")
        @test_throws ArgumentError output(["--confidence", bad])
    end
end
end
