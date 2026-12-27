module Chapter37MMLUScoreReplay
using Test
using JSON3

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "evaluate_mmlu_scores.jl"))

@testset "Frozen MMLU scores recover all predictions and answers in reference order" begin
    path = joinpath(@__DIR__, "fixtures", "mmlu_loglikelihood_reference_qwen3_0_6b.json")
    reference = JSON3.read(read(path, String))
    # Independently computed from the four reference log likelihoods per
    # item. Temperature changes calibration but preserves the winning letter.
    for (summary, temperature, nll, brier) in (
        (MMLUScoreReplay.evaluate(), 1.0, 1.8839051946619778, 0.8773769298437848),
        (MMLUScoreReplay.evaluate(; temperature=2), 2.0, 1.4681529748809492, 0.7711983798761607),
    )
        @test summary.temperature === temperature
        @test summary.count == summary.covered == length(summary.results) == 200
        @test summary.coverage == 1.0
        @test summary.correct == reference.correct_count == 70
        @test summary.accuracy == summary.covered_accuracy == reference.accuracy
        @test [r.best_index for r in summary.results] ==
              [entry.prediction_index + 1 for entry in reference.items]
        @test [r.target_index for r in summary.results] ==
              [entry.answer_index + 1 for entry in reference.items]
        @test [r.correct for r in summary.results] == [entry.correct for entry in reference.items]
        @test isapprox(summary.mean_nll, nll; rtol=1e-12)
        @test isapprox(summary.mean_brier, brier; rtol=1e-12)
    end
end

@testset "Replay run_qwen3_eval JSONL and reject incomplete or ambiguous data" begin
    mktempdir() do directory
        path = joinpath(directory, "mmlu_loglikelihood_items.jsonl")
        a = (; id="mmlu/z/1", protocol="mmlu_loglikelihood", expected="D",
             subject="z", extracted="D", correct=true,
             detail=(; logprobs=[-4.0, -4.0, -4.0, -4 + log(9)]))
        b = (; id="mmlu/a/2", protocol="mmlu_loglikelihood", expected="B",
             detail=(; logprobs=fill(-2000, 4)))
        function write_items(items...)
            open(path, "w") do io
                for item in items
                    println(io, JSON3.write(item))
                    println(io, "  ")
                end
            end
            return path
        end

        # T=2 gives weights (1,1,1,3) and (1,1,1,1). The second row has
        # no representable unnormalized mass in Float64 and ties on A.
        summary = MMLUScoreReplay.evaluate(write_items(a, b); temperature=2)
        @test summary.count == summary.covered == 2
        @test summary.correct == 1 && summary.accuracy == 0.5
        @test [r.best_index for r in summary.results] == [4, 1]
        @test [r.target_index for r in summary.results] == [4, 2]
        @test [r.probability for r in summary.results] ≈ [1/2, 1/4]
        @test summary.mean_nll ≈ (log(2) + log(4)) / 2
        @test summary.mean_brier ≈ (1/3 + 3/4) / 2

        @test_throws ArgumentError MMLUScoreReplay.evaluate(write_items())
        @test_throws ArgumentError MMLUScoreReplay.evaluate(write_items(a, b, a))
        for bad in ((; id=""), (; id=7), (; protocol="mmlu_generative"),
                    (; expected="E"), (; expected=1), (; detail=nothing),
                    (; detail=(; scores=zeros(4))))
            @test_throws ArgumentError MMLUScoreReplay.evaluate(write_items(a, merge(b, bad)))
        end
        for logprobs in (zeros(3), zeros(5), (0, 0, true, 0), (0, 0, "0", 0))
            bad = merge(b, (; detail=(; logprobs)))
            @test_throws ArgumentError MMLUScoreReplay.evaluate(write_items(a, bad))
        end
    end
end
end
