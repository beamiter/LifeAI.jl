module Chapter37MMLUCoverageCurve
using Test
using JSON3

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "mmlu_coverage_curve.jl"))

function output(args)
    io = IOBuffer()
    MMLUCoverageCurve.main(args; io)
    return String(take!(io))
end

@testset "Seven coverage targets on the frozen MMLU scores" begin
    lines = split(chomp(output(["--csv"])), '\n')
    @test first(lines) == "target,min_coverage,max_coverage,below_target_groups,always_hit," *
        "never_hit,hit_changed,size_changed,always_keep_all,min_mean_size,max_mean_size," *
        "mean_size,mean_excluded,always_narrow_hit,always_empty"
    # Independent enumeration of each held-out prediction at each target.
    reference = (
        [0.25, 0.1875, 0.3875, 2, 42, 129, 29, 76, 0, 0.51875, 0.98125, 0.7325, 3.2675, 42, 15],
        [0.5, 0.41875, 0.61875, 2, 88, 81, 31, 109, 0, 1.275, 2.13125, 1.755, 2.245, 85, 0],
        [0.75, 0.6875, 0.85, 3, 141, 36, 23, 81, 24, 2.4625, 3.09375, 2.745, 1.255, 85, 0],
        [0.8, 0.7375, 0.8625, 2, 151, 30, 19, 74, 39, 2.68125, 3.175, 2.9425, 1.0575, 80, 0],
        [0.9, 0.86875, 0.94375, 1, 178, 13, 9, 55, 104, 3.26875, 3.6625, 3.52, 0.48, 40, 0],
        [0.95, 0.8875, 0.98125, 1, 182, 5, 13, 47, 135, 3.49375, 3.83125, 3.7275, 0.2725, 22, 0],
        [0.99, 1.0, 1.0, 0, 200, 0, 0, 0, 200, 4.0, 4.0, 4.0, 0.0, 0, 0],
    )
    @test length(lines) == length(reference) + 1
    for (line, expected) in zip(lines[2:end], reference)
        @test isapprox(parse.(Float64, split(line, ',')), expected; rtol=1e-13)
    end
    summary = output(String[])
    @test occursin("200 questions", summary) && occursin("overlap", summary)
    @test occursin("0.86875 to 0.94375", summary)
end

@testset "Custom target order, unequal group sizes and invalid CLI inputs" begin
    mktempdir() do dir
        path = joinpath(dir, "items.jsonl")
        a = (; id="mmlu/test/0", protocol="mmlu_loglikelihood", expected="D",
             detail=(; logprobs=[-4.0, -4, -4, -4 + log(9)]))
        b = merge(a, (; id="mmlu/test/1", detail=(; logprobs=fill(-4.0, 4))))
        c = merge(a, (; id="mmlu/test/2", expected="A"))
        d = merge(a, (; id="mmlu/test/3"))
        write(path, join(JSON3.write.((d, c, a, b)), '\n'), "\n")
        args = [path, "--groups", "3", "--temperature", "2"]
        grid = [args; "--coverages"; "0.75,0.25,0.5"]
        csv = split(chomp(output([grid; "--csv"])), '\n')
        rows = [parse.(Float64, split(line, ',')) for line in csv[2:end]]
        @test first.(rows) == [0.75, 0.25, 0.5]
        @test rows[1] == [0.75, 1, 1, 0, 4, 0, 0, 0, 4, 4, 4, 4, 0, 0, 0]
        # The three held-out groups retain 1, 3 and 12 choices across 2, 3
        # and 3 evaluations. The resulting mean over all evaluations is 16/8.
        # In input order the held-out sizes are (1,4), (1,1), (1,4),
        # and (0,4). Three questions change size, one changes hit status.
        for row in rows[2:end]
            @test row[2:end] == [0, 1, 1, 2, 1, 1, 3, 0, 0.5, 4, 2, 2, 0, 0]
        end
        @test occursin("3 calibration groups, temperature 2.0", output(grid))
        for bad in ("", "0", "-1", "1.1", "NaN", "Inf", "x", "0.5,,0.9",
                    "0.5,0.5", "0.5,0.50000000000000001")
            @test_throws ArgumentError output([args; "--coverages"; bad])
        end
        for invalid in ([path, path], ["--unknown"], ["--coverages"], ["--temperature"],
                        [path, "--groups", "1"], [path, "--groups", "3.5"],
                        [path, "--groups", string(typemax(Int))],
                        [path, "--groups", "3", "--temperature", "0"],
                        [grid; "--coverages"; "0.9"])
            @test_throws ArgumentError output(invalid)
        end
    end
end

@testset "Standalone HTML preserves the requested order of coverage targets" begin
    targets = ("0.9", "0.25", "0.8")
    html = output(["--html", "--coverages", join(targets, ',')])
    @test occursin(r"<html\b"i, html) && occursin("覆盖", html)
    @test !occursin(r"<script\b|\son\w+\s*=|javascript:|@import\b"i, html)
    # Local fragments and embedded data need no external files or network.
    refs = eachmatch(r"""(?:\b(?:href|src|srcset)\s*=\s*|url\(\s*)["']?([^\s"')>]+)"""i, html)
    @test all(m -> startswith(m[1], "#") || startswith(m[1], "data:"), refs)
    tags = [m.match for m in eachmatch(r"<details\b[^>]*>"i, html)]
    @test length(tags) == length(targets) == length(findall(r"</details\s*>"i, html))
    for (tag, target) in zip(tags, targets)
        @test occursin("data-target=\"$target\"", tag)
    end
    for args in (["--csv", "--html"], ["--html", "--csv"], ["--html", "--html"])
        @test_throws ArgumentError output(args)
    end
end

end
