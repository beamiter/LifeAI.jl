module Chapter37MMLUCalibration
using Test
using JSON3

include(joinpath(@__DIR__, "..", "..", "..", "..", "scripts", "calibrate_mmlu_scores.jl"))

@testset "Frozen MMLU calibration and held-out evaluation" begin
    path = joinpath(@__DIR__, "fixtures", "mmlu_loglikelihood_reference_qwen3_0_6b.json")
    reference = JSON3.read(read(path, String))
    # Each subject has 25 items. Reserve 0, 5, 10, 15 and 20 for fitting.
    held_out = [r for r in reference.items if parse(Int, last(split(r.id, '/'))) % 5 != 0]
    (; fit, baseline, calibrated) = MMLUCalibration.calibrate()
    @test fit.count == fit.covered == 40
    @test fit.metric === :nll && fit.temperature === 4.0
    # Independently calculated from the four frozen log likelihoods in Python.
    best = only(filter(t -> t.temperature == fit.temperature, fit.trials))
    @test isapprox(best.mean_nll, 1.3469378079370569; rtol=1e-12)
    @test isapprox(best.mean_brier, 0.7146262531212704; rtol=1e-12)
    for (summary, temperature, nll, brier) in (
        (baseline, 1.0, 1.9047535907165905, 0.8951087714980526),
        (calibrated, 4.0, 1.372529380572924, 0.741351526596543),
    )
        @test summary.temperature === temperature
        @test summary.count == summary.covered == length(held_out) == 160
        @test summary.correct == 52 && summary.accuracy == 52/160
        @test [r.best_index for r in summary.results] == [r.prediction_index + 1 for r in held_out]
        @test [r.target_index for r in summary.results] == [r.answer_index + 1 for r in held_out]
        @test isapprox(summary.mean_nll, nll; rtol=1e-12)
        @test isapprox(summary.mean_brier, brier; rtol=1e-12)
    end
end

@testset "Fit on one JSONL and evaluate on a separate set of prompts" begin
    mktempdir() do directory
        train = joinpath(directory, "calibration.jsonl")
        test = joinpath(directory, "evaluation.jsonl")
        function write_items(path, items...)
            open(path, "w") do io
                for item in items
                    println(io, JSON3.write(item))
                end
            end
        end
        hash = repeat("ab01", 16)
        a = (; id="mmlu/example/0", protocol="mmlu_loglikelihood", expected="B",
             prompt_sha256=hash, detail=(; logprobs=[-4 + log(9), -4.0, -4.0, -4.0]))
        b = (; id="mmlu/example/1", protocol=a.protocol, expected="A", detail=a.detail)
        write_items(train, a)
        write_items(test, b)
        options = (; temperatures=(0.5, 1.0, 2.0), metric=:brier)
        (; fit, baseline, calibrated) = MMLUCalibration.calibrate(train, test; options...)
        @test fit.count == fit.covered == 1
        @test fit.metric === :brier && fit.temperature === 2.0
        @test [r.temperature for r in fit.trials] == collect(options.temperatures)
        # The calibration answer is B. Warming moves mass away from A,
        # improving the calibration loss but worsening the held-out loss.
        @test baseline.correct == calibrated.correct == 1
        @test only(baseline.results).probability ≈ 3/4
        @test only(calibrated.results).probability ≈ 1/2
        @test baseline.mean_brier ≈ 1/12
        @test calibrated.mean_brier ≈ 1/3
        @test_throws ArgumentError MMLUCalibration.main([train])
        @test_throws ArgumentError MMLUCalibration.main([train, test, "--metric", "accuracy"])
        @test_throws ArgumentError MMLUCalibration.main([train, test, "--temperatures", "1,1.0"])
        write_items(test, merge(b, (; expected="C")))
        changed = MMLUCalibration.calibrate(train, test; options...)
        @test changed.fit == fit
        @test changed.calibrated.correct == 0
        @test only(changed.calibrated.results).probability ≈ 1/6

        # Detect overlaps even beyond the first row and under renamed IDs.
        write_items(test, b, merge(b, (; id=a.id)))
        @test_throws ArgumentError MMLUCalibration.calibrate(train, test)
        write_items(test, b, merge(a, (; id="mmlu/example/2", prompt_sha256=uppercase(hash))))
        @test_throws ArgumentError MMLUCalibration.calibrate(train, test)
        for invalid in (123, repeat("a", 63), repeat("z", 64))
            write_items(test, merge(b, (; prompt_sha256=invalid)))
            @test_throws ArgumentError MMLUCalibration.calibrate(train, test)
        end
        write_items(test)
        @test_throws ArgumentError MMLUCalibration.calibrate(train, test)
        write_items(test, b)
        write_items(train)
        @test_throws ArgumentError MMLUCalibration.calibrate(train, test)
    end
end
end
