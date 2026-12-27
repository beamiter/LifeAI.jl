module Chapter37PlanShortlistAudit
using Test
using JSON3

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "plan_shortlist_audit.jl"))

function output(args)
    io = IOBuffer()
    PlanShortlistAudit.main(args; io)
    return String(take!(io))
end

plan(args) = only(JSON3.read(output([args; "--json"])))

@testset "Plan fixed shortlist audits from the Chapter 216 example rate" begin
    rows = JSON3.read(output(["--json"]))
    @test [p.misses for p in rows] == collect(0:3)
    @test all(p -> p.shortlist_rate == 13/40 && p.assurance == 0.9, rows)
    @test all(p -> p.max_miss == 0.1 && p.confidence == 0.95 && p.max_count == 1_000_000, rows)
    @test all(p -> p.status == "ready" && p.upper_miss <= p.max_miss, rows)
    @test [p.required_shortlists for p in rows] == [29, 46, 61, 76]
    @test [p.questions for p in rows] == [107, 164, 213, 263]
    @test [p.probability for p in rows] ≈ [0.904002058516742, 0.904567901365272,
                                           0.900145541753088, 0.906478865669398] rtol=1e-12
    summary = output(String[])
    @test occursin("collecting enough shortlists", summary) && occursin("questions 164", summary)
    csv = split(chomp(output(["--csv"])), '\n')
    @test length(csv) == 5
    @test first(csv) == "misses,max_miss,confidence,shortlist_rate,assurance,max_count,status," *
                        "required_shortlists,upper_miss,questions,probability"
    for (line, row) in zip(csv[2:end], rows)
        fields = split(line, ',')
        @test length(fields) == length(row)
        @test fields[7] == row.status
        @test parse(Int, fields[8]) == row.required_shortlists
        @test parse(Int, fields[10]) == row.questions
        @test parse(Float64, fields[11]) ≈ row.probability
    end
end

@testset "One scenario, exact boundaries, and missing values" begin
    args = ["--misses", "1", "--confidence", "0.5", "--max-miss", "0.5",
            "--shortlist-rate", "0.5", "--assurance", "0.5"]
    p = plan([args; "--max-count"; "5"])
    @test p.status == "ready" && p.required_shortlists == 3 && p.questions == 5
    @test p.upper_miss == 0.5 && p.probability ≈ 0.5
    capped = plan([args; "--max-count"; "4"])
    @test capped.status == "limit" && capped.required_shortlists == 3
    @test isnothing(capped.questions) && isnothing(capped.probability)
    @test endswith(chomp(output(["--csv"; args; "--max-count"; "4"])), ",limit,3,0.5,,")
    zero = ["--misses", "0"]
    short = plan([zero; "--max-count"; "28"])
    @test short.status == "limit" && isnothing(short.required_shortlists) && isnothing(short.upper_miss)
    for (flag, value, status) in (("--shortlist-rate", "0", "no_shortlists"),
                                  ("--assurance", "1", "unattainable"),
                                  ("--max-miss", "0", "impossible"))
        result = plan([zero; flag; value])
        @test result.status == status && isnothing(result.questions) && isnothing(result.probability)
    end
    certain = plan([zero; "--shortlist-rate"; "1"; "--assurance"; "1"])
    @test certain.status == "ready" && certain.questions == 29 && certain.probability == 1
end

@testset "CLI validation and offline report" begin
    @test output(["-h"]) == output(["--help"])
    @test occursin("--shortlist-rate", output(["--help"]))
    for args in (["--csv", "--html"], ["--json", "--csv"], ["--html", "--html"],
                 ["--unknown"], ["file.jsonl"], ["--help", "--csv"])
        @test_throws ArgumentError output(args)
    end
    for key in ("--misses", "--max-miss", "--confidence", "--shortlist-rate", "--assurance", "--max-count")
        @test_throws ArgumentError output([key])
        for bad in ("-1", "NaN", "Inf", "bad")
            @test_throws ArgumentError output([key, bad])
        end
        value = key in ("--misses", "--max-count") ? "2" : "0.5"
        @test_throws ArgumentError output([key, value, key, value])
    end
    for args in (["--max-miss", "1.1"], ["--confidence", "0"], ["--confidence", "1"],
                 ["--shortlist-rate", "1.01"], ["--assurance", "0"], ["--assurance", "1.001"],
                 ["--misses", "1.5"], ["--misses", "1000000001"], ["--max-count", "1000000001"],
                 ["--max-count", "0"], ["--max-count", "10.5"])
        @test_throws ArgumentError output(args)
    end
    for args in (["--html"], ["--shortlist-rate", "0", "--html"])
        html = output(args)
        @test occursin("lang=\"zh-CN\"", html) && occursin("候选", html)
        @test !occursin(r"<script\b|\son\w+\s*=|javascript:|@import\b|(?:href|src)\s*=|url\("i, html)
    end
end

@testset "Independent pilot counts in all output formats" begin
    args = ["--pilot", "13/40", "--misses", "1"]
    p = plan(args)
    @test p.questions == 264 && p.observed_questions == 164
    @test p.probability ≈ 0.9018587854020783 rtol=1e-12
    @test p.shortlist_rate ≈ 0.2041340957960025 && p.observed_rate == 0.325
    @test p.pilot_confidence == p.confidence == 0.95
    @test plan([args; "--pilot-confidence"; "0.99"]).questions > p.questions
    @test plan(["--misses", "0", "--pilot", "0/5"]).status == "no_shortlists"
    @test occursin("Pilot 13/40", output(args))
    @test occursin("questions at observed rate 164", output(args))
    header, line = split(chomp(output([args; "--csv"])), '\n')
    @test endswith(header, "pilot_shortlisted,pilot_questions,pilot_confidence,observed_rate,observed_questions")
    @test endswith(line, ",13,40,0.95,0.325,164")
    html = output([args; "--html"])
    @test all(x -> occursin(x, html), ("展示率单侧下界", "20.413%", "264 题", "164 题", "先导"))
    @test occursin("展示率下界为零", output(["--pilot", "0/40", "--html"]))
    @test !occursin("先导", output(["--html"]))
    for bad in ("", "-1/10", "0/0", "11/10", "10", "1/2/3", "3/", "/5", "2.0/3", "a/b")
        @test_throws ArgumentError output(["--pilot", bad])
    end
    for invalid in (["--pilot"], ["--pilot-confidence", "0.8"], [args; "--pilot"; "1/2"],
                    [args; "--shortlist-rate"; "0.3"], [args; "--pilot-confidence"; "1"])
        @test_throws ArgumentError output(invalid)
    end
end

@testset "Fixed budgets, pilot comparison and CLI validation" begin
    args = ["--pilot", "13/40", "--questions", "264,164,263"]
    rows = JSON3.read(output([args; "--json"]))
    @test [p.questions for p in rows] == [264, 164, 263]
    @test [p.shortlists for p in rows] == [46, 27, 45]
    @test [p.miss_budget for p in rows] == [1, nothing, 0]
    @test [p.observed_miss_budget for p in rows] == [3, 1, 3]
    @test rows[2].status == "insufficient" && rows[2].zero_miss_upper > 0.1
    @test plan(["--questions", "164"]).miss_budget == 1
    @test occursin("Questions 264, shortlists 46", output(args))
    csv = split(chomp(output([args; "--csv"])), '\n')
    @test length(csv) == 4 && endswith(first(csv), "observed_shortlists,observed_miss_budget")
    @test endswith(csv[2], ",76,3") && occursin(",,,0.105", csv[3])
    html = output([args; "--html"])
    @test all(x -> occursin(x, html), ("零遗漏也不足", "46 份", "按观测值 3 次", "9.9024%"))
    @test !occursin(r"<script\b|\son\w+\s*=|javascript:|@import\b|(?:href|src)\s*=|url\("i, html)
    @test occursin("无法确保收齐", output(["--questions", "1", "--pilot", "0/5", "--html"]))
    @test occursin("无法证明零遗漏", output(["--questions", "164", "--max-miss", "0", "--html"]))
    for bad in ("", "0", "-1", "1.5", "1,,2", ",1", "1,", "2,2", "x", "2,1000000001")
        @test_throws ArgumentError output(["--questions", bad])
    end
    for flag in ("--questions", "--max-count", "--misses")
        @test_throws ArgumentError output([args; flag; "1"])
    end
    @test_throws ArgumentError output(["--questions"])
end
end
