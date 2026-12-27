module Chapter37MMLUSplits
using Test
using JSON3

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "compare_mmlu_splits.jl"))

function output(args)
    io = IOBuffer()
    MMLUSplitComparison.main(args; io)
    return String(take!(io))
end

@testset "Frozen MMLU groups match five separate held-out evaluations" begin
    csv = split(chomp(output(["--csv"])), '\n')
    @test length(csv) == 6
    @test first(csv) == "remainder,calibration_count,evaluation_count,rank,threshold,hits,coverage," *
                       "mean_size,size_0,size_1,size_2,size_3,size_4,singleton_hits"
    # Independently computed from the four reference log likelihoods per question.
    reference = (
        (5.038823815556494, 151, 3.6625, [0, 2, 9, 30, 119], 2),
        (4.657213687653391, 148, 3.54375, [0, 4, 9, 43, 104], 2),
        (4.626243635059211, 146, 3.51875, [0, 3, 10, 48, 99], 1),
        (3.7169832095330753, 139, 3.26875, [0, 8, 18, 57, 77], 5),
        (4.727719891651350, 150, 3.60625, [0, 1, 9, 42, 108], 1),
    )
    for (i, (threshold, hits, mean_size, sizes, singletons)) in enumerate(reference)
        row = parse.(Float64, split(csv[i + 1], ','))
        @test row[1:4] == [i - 1, 40, 160, 37]
        @test isapprox(row[5], threshold; rtol=1e-12)
        @test row[6:end] == [hits; hits/160; mean_size; sizes; singletons]
    end
    summary = output(String[])
    @test occursin("0.86875 to 0.94375", summary)
    @test occursin("9/200", summary) && occursin("55/200", summary)
    @test occursin("overlap", summary)
end

@testset "JSONL groups follow question numbers and preserve original order" begin
    mktempdir() do dir
        path = joinpath(dir, "scores.jsonl")
        save(rows...) = write(path, join(JSON3.write.(rows), '\n'), "\n")
        # At T=2, scores give D half the mass and each other option one sixth.
        a = (; id="mmlu/subject/6", protocol="mmlu_loglikelihood", expected="D",
             prompt_sha256=repeat("abcd", 16), detail=(; logprobs=[-4.0, -4, -4, -4 + log(9)]))
        b = (; id="mmlu/subject/7", protocol=a.protocol, expected="D",
             detail=(; logprobs=fill(-4.0, 4)))
        c = (; id="mmlu/subject/8", protocol=a.protocol, expected="C", detail=a.detail)
        save(c, a, b)
        options = ["--groups", "3", path, "--coverage", "0.5", "--temperature", "2"]
        records = JSON3.read.(split(chomp(output([options; "--jsonl"])), '\n'))
        @test [r.id for r in records] == [c.id, a.id, b.id]
        @test [r.group for r in records] == [2, 0, 1]
        @test all(r -> r.attempts == 2, records)
        @test [r.hits for r in records] == [0, 2, 1]
        @test [r.min_size for r in records] == [1, 1, 0]
        @test [r.max_size for r in records] == [1, 4, 4]
        csv = split(chomp(output([options; "--csv"])), '\n')
        @test [parse(Float64, split(line, ',')[5]) for line in csv[2:end]] ≈ log.([2, 4, 6])

        for args in (["--csv", "--jsonl"], ["--unknown"], ["--groups"], [path, path],
                     [path, "--groups", "1"], [path, "--groups", "3.0"],
                     [path, "--groups", string(typemax(Int))],
                     [path, "--groups", string(big(typemax(Int)) + 1)],
                     [path, "--groups", "3", "--coverage", "1.1"],
                     [path, "--groups", "3", "--temperature", "0"])
            @test_throws ArgumentError MMLUSplitComparison.main(args; io=devnull)
        end
        for bad in (a, merge(c, (; id="mmlu/subject/9")),
                    merge(c, (; prompt_sha256=uppercase(a.prompt_sha256))),
                    merge(c, (; prompt_sha256="malformed")))
            save(a, b, bad)
            @test_throws ArgumentError MMLUSplitComparison.main(options; io=devnull)
        end
        for suffix in ("", "two", "-1", "+2", " 2", "2.0", "0x02")
            save(a, b, merge(c, (; id="mmlu/subject/$suffix")))
            @test_throws ArgumentError MMLUSplitComparison.main(options; io=devnull)
        end
    end
end

end
