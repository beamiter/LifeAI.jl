module Chapter37MMLUMarginPolicy
using Test
using JSON3

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "mmlu_margin_policy.jl"))

function output(args)
    io = IOBuffer()
    MMLUMarginPolicy.main(args; io)
    return String(take!(io))
end

const HEADER = "min_margin,answered,correct,errors,answer_rate,risk,accuracy,selected"

@testset "Margin selection on 40 calibration questions and 160 held-out questions" begin
    # Independent enumeration of the four frozen log likelihoods per question.
    (; fit, evaluation) = MMLUMarginPolicy.evaluate()
    @test fit.count == 40 && fit.max_risk == 0.25
    @test fit.min_margin ≈ 2.346378207206726
    @test evaluation.count == 160 && evaluation.answered == 20
    @test evaluation.correct == 8 && evaluation.errors == 12
    @test evaluation.answer_rate == 0.125 && evaluation.risk == 0.6
    summary = output(String[])
    @test occursin("8/40", summary) && occursin("20/160", summary)
    @test occursin("risk 0.6", summary)

    # Risk first reaches 0.5 at 18 answers, exceeds it, then returns to
    # 0.5 at 36 answers. The CSV marks only the largest valid prefix.
    lines = split(chomp(output(["--csv", "--max-risk", "0.5"])), '\n')
    @test first(lines) == HEADER && length(lines) == 41
    rows = [parse.(Float64, split(line, ',')) for line in lines[2:end]]
    @test issorted(first.(rows); rev=true)
    @test [r[2] for r in rows] == 1:40
    @test rows[18][6] == rows[36][6] == 0.5 < rows[19][6]
    @test findall(r -> last(r) == 1, rows) == [36]
    @test rows[36] ≈ [0.28575897216796875, 36, 18, 18, 0.9, 0.5, 0.5, 1]
end

@testset "Independent JSONL inputs, ties, abstentions and leakage checks" begin
    mktempdir() do directory
        train, test = joinpath(directory, "train.jsonl"), joinpath(directory, "test.jsonl")
        save(path, rows...) = write(path, join(JSON3.write.(rows), '\n'), "\n")
        item(id, gap, expected) = (; id, expected, protocol="mmlu_loglikelihood",
                                    detail=(; logprobs=[-4, -4, -1 - gap, -1]))
        a = merge(item("a", 2, "D"), (; prompt_sha256=repeat("abcd", 16)))
        b, c = item("b", 1, "A"), item("c", 1, "D")
        save(train, a, b, c)
        hit, miss = item("hit", 2, "D"), item("miss", 3, "C")
        tie, low = item("tie", 0, "A"), item("low", 1, "D")
        save(test, low, miss, hit, tie)
        args = [train, "--max-risk", "0", test]
        lines = split(chomp(output([args; "--csv"])), '\n')
        @test length(lines) == 3
        @test parse.(Float64, split(lines[2], ',')) == [2, 1, 1, 0, 1/3, 0, 1, 1]
        @test parse.(Float64, split(lines[3], ',')) == [1, 3, 2, 1, 1, 1/3, 2/3, 0]
        records = JSON3.read.(split(chomp(output([args; "--jsonl"])), '\n'))
        @test [r.id for r in records] == ["low", "miss", "hit", "tie"]
        @test [r.margin for r in records] == [1, 3, 2, 0]
        @test [r.reason for r in records] == ["low_margin", "accepted", "accepted", "tie"]
        @test [r.prediction for r in records] == [nothing, "D", "D", nothing]
        @test [r.expected for r in records] == ["D", "C", "D", "A"]
        @test [r.correct for r in records] == [false, false, true, false]
        save(test, merge(low, (; expected="B")))
        @test output([args; "--csv"]) == join(lines, '\n') * "\n"

        # An infeasible risk budget and an entirely tied calibration set
        # both abstain, but the latter has no nonempty prefix to export.
        save(train, b)
        row = JSON3.read(output([args; "--jsonl"]))
        @test row.prediction === nothing && row.reason == "no_threshold"
        @test occursin("risk N/A", output(args))
        @test endswith(output([args; "--csv"]), ",0\n")
        save(train, tie)
        @test output([args; "--csv"]) == HEADER * "\n"
        @test occursin("0/1", output(args))

        save(train, a)
        for bad in (a, merge(low, (; prompt_sha256=uppercase(a.prompt_sha256))),
                    merge(low, (; prompt_sha256="bad")), merge(low, (; expected="E")))
            save(test, bad)
            @test_throws ArgumentError output(args)
        end
        save(test, low, low)
        @test_throws ArgumentError output(args)
    end
end

@testset "Rotate the calibration group on the frozen scores" begin
    lines = split(chomp(output(["--rotate"])), '\n')
    @test length(lines) == 6
    @test first(lines) == "group,min_margin,calibration_errors,calibration_answered," *
                          "held_out_errors,held_out_answered,held_out_risk"
    # Independent scans of the positive margins in each 40-question group.
    @test parse.(Float64, split(lines[2], ',')) ≈ [0, 2.346378207206726, 2, 8, 12, 20, 0.6]
    @test lines[3] == "1,,0,0,0,0,"
    @test parse.(Float64, split(lines[4], ',')) ≈ [2, 1.5643978118896484, 2, 8, 31, 50, 0.62]
    @test lines[5] == "3,,0,0,0,0,"
    # Group 4 finds a valid threshold, but no held-out item reaches it.
    group4 = split(lines[6], ','; keepempty=true)
    @test parse.(Float64, group4[1:6]) ≈ [4, 5.41812726855278, 0, 1, 0, 0]
    @test length(group4) == 7 && isempty(last(group4))
    strict = split(chomp(output(["--max-risk", "0", "--rotate"])), '\n')
    @test parse.(Float64, split(strict[2], ',')) ≈ [0, 3.372163772583008, 0, 3, 5, 9, 5/9]
    @test parse.(Float64, split(strict[4], ',')) ≈ [2, 3.9167497158050537, 0, 2, 2, 4, 0.5]
    @test strict[[3, 5, 6]] == lines[[3, 5, 6]]
    for args in (["--rotate", "--csv"], ["--jsonl", "--rotate"], ["--rotate", "--rotate"],
                 ["--rotate", "a"], ["a", "b", "--rotate"], ["--rotate", "--max-risk", "NaN"])
        @test_throws ArgumentError output(args)
    end
end

@testset "Margin policy CLI options" begin
    @test occursin("--max-risk", output(["--help"]))
    @test output(["-h"]) == output(["--help"])
    for args in (["--csv", "--jsonl"], ["--jsonl", "--csv"], ["--csv", "--csv"],
                 ["--max-risk", "0", "--max-risk", "1"], ["--unknown"], ["--max-risk"],
                 ["a"], ["a", "b", "c"])
        @test_throws ArgumentError output(args)
    end
    for bad in ("", "x", "NaN", "Inf", "-0.1", "1.1")
        @test_throws ArgumentError output(["--max-risk", bad])
    end
end

@testset "Offline HTML separates calibration and held-out error rates" begin
    html = output(["--html"])
    @test startswith(lowercase(strip(html)), "<!doctype html>")
    @test occursin("lang=\"zh-CN\"", html) && occursin("作答错误率", html)
    @test occursin("25%", html) && occursin("60%", html)
    sections = [m.match for m in eachmatch(r"<section\b.*?</section>"is, html)]
    @test length(sections) == 2
    @test any(s -> occursin("校准集", s), sections) && any(s -> occursin("留出集", s), sections)
    @test !occursin(r"<script\b|\son\w+\s*=|javascript:|@import\b"i, html)
    refs = eachmatch(r"""(?:\b(?:href|src|srcset)\s*=\s*|url\(\s*)["']?([^\s"')>]+)"""i, html)
    @test all(m -> startswith(m[1], "#") || startswith(m[1], "data:"), refs)
    mktempdir() do dir
        train, test = joinpath(dir, "train.jsonl"), joinpath(dir, "test.jsonl")
        item(id) = (; id, protocol="mmlu_loglikelihood", expected="A",
                     detail=(; logprobs=[-4, -3, -2, -1]))
        write(train, JSON3.write(item("<b>private-train</b>")), "\n")
        write(test, JSON3.write(item("<script>private-test</script>")), "\n")
        rejected = output([train, test, "--max-risk", "0", "--html"])
        @test !occursin("private-", rejected) && !occursin(r"<script\b"i, rejected)
        @test occursin("未定义", rejected) && occursin("没有达标门槛", rejected)
    end
    for args in (["--html", "--csv"], ["--jsonl", "--html"], ["--html", "--rotate"],
                 ["--html", "--html"])
        @test_throws ArgumentError output(args)
    end
end

end
