module Chapter37MMLUPredictionSets
using Test
using JSON3

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "predict_mmlu_sets.jl"))

@testset "Prediction set sizes and held-out hits on the frozen MMLU split" begin
    # Independently computed in Python from the four log likelihoods per item.
    for (run, rank, threshold, hits, mean_size, histogram, accuracy) in (
        (MMLUPredictionSets.evaluate(), 37, 5.038823815556494, 151, 3.6625, [0, 2, 9, 30, 119], 1.0),
        (MMLUPredictionSets.evaluate(; coverage=0.5), 21, 1.7134627823988113, 88, 1.86875,
         [0, 54, 73, 33, 0], 21/54),
        (MMLUPredictionSets.evaluate(; coverage=0.99), 41, Inf, 160, 4.0, [0, 0, 0, 0, 160], nothing),
    )
        (; calibration, quality, sizes) = run
        @test calibration.count == 40 && calibration.rank == rank
        @test isapprox(calibration.threshold, threshold; rtol=1e-12)
        @test quality.count == 160 && quality.hits == hits && quality.coverage == hits/160
        @test quality.mean_size == mean_size && sizes == histogram
        @test quality.singleton_accuracy == accuracy
    end
end

@testset "Prediction set JSONL inputs, leakage checks and CLI arguments" begin
    mktempdir() do directory
        train, test = joinpath(directory, "train.jsonl"), joinpath(directory, "test.jsonl")
        a = (; id="mmlu/example/0", protocol="mmlu_loglikelihood", expected="D",
             prompt_sha256=repeat("ab01", 16), detail=(; logprobs=[-4.0, -4.0, -4.0, -4 + log(9)]))
        b = (; id="mmlu/example/1", protocol=a.protocol, expected="D", detail=a.detail)
        c = merge(b, (; id="mmlu/example/2", expected="C", detail=(; logprobs=fill(-4.0, 4))))
        write(train, JSON3.write(a), "\n")
        write(test, JSON3.write(b), "\n", JSON3.write(c), "\n")
        # Temperature 2 gives D half the mass. The uniform question has no
        # choice reaching that threshold.
        run = MMLUPredictionSets.evaluate(train, test; coverage=0.5, temperature=2)
        @test run.calibration.threshold ≈ log(2)
        @test run.sizes == [1, 1, 0, 0, 0] && run.quality.hits == 1
        @test first(run.quality.results).singleton_index == 4
        @test only(first(run.quality.results).probabilities) ≈ 0.5
        options = [train, test, "--coverage", "0.5", "--temperature", "2"]
        MMLUPredictionSets.main(options; io=devnull)
        io = IOBuffer()
        MMLUPredictionSets.main([options; "--jsonl"]; io)
        lines = readlines(seekstart(io))
        @test length(lines) == 2
        hit, miss = JSON3.read.(lines)
        @test hit.id == b.id && hit.expected == "D" && hit.hit === true
        @test hit.choices == ["D"] && hit.singleton == "D"
        @test only(hit.probabilities) ≈ 0.5
        @test miss.id == c.id && miss.expected == "C" && miss.hit === false
        @test miss.choices == [] && miss.probabilities == [] && isnothing(miss.singleton)
        for args in ([train], [train, test, "--coverage", "1.1"], [train, test, "--temperature", "0"],
                     ["--coverage"], ["--unknown"])
            @test_throws ArgumentError MMLUPredictionSets.main(args)
        end
        for overlap in (merge(b, (; id=a.id)), merge(b, (; prompt_sha256=uppercase(a.prompt_sha256))))
            write(test, JSON3.write(overlap), "\n")
            @test_throws ArgumentError MMLUPredictionSets.evaluate(train, test)
        end
    end
end
end
