#!/usr/bin/env julia
# Replay Chapter 37 or two disjoint JSONL files with a fixed temperature.
module MMLUPredictionSets

import LifeAI
using JSON3
include("calibrate_mmlu_scores.jl")

function evaluate(calibration_path=nothing, evaluation_path=nothing; coverage=0.9, temperature=1)
    (; train, held_out, ids) = MMLUCalibration.split_inputs(calibration_path, evaluation_path)
    calibration = LifeAI.fit_continuation_set(train...; coverage, temperature)
    quality = LifeAI.evaluate_continuation_sets(calibration, held_out...)
    sizes = zeros(Int, length(LifeAI.MMLU_LETTERS) + 1)
    for row in quality.results
        sizes[length(row.indices) + 1] += 1
    end
    return (; calibration, quality, sizes, ids)
end

function write_predictions(io, ids, results)
    letters = LifeAI.MMLU_LETTERS
    for (id, row) in zip(ids, results)
        choices = [letters[i] for i in row.indices]
        singleton = isnothing(row.singleton_index) ? nothing : letters[row.singleton_index]
        expected = letters[row.target_index]
        println(io, JSON3.write((; id, choices, row.probabilities, singleton, expected, row.hit)))
    end
end

function main(args; io=stdout)
    usage = "julia --project=. scripts/predict_mmlu_sets.jl " *
        "[CALIBRATION.jsonl EVALUATION.jsonl] [--coverage C] [--temperature T] [--jsonl]"
    args in (["-h"], ["--help"]) && return println(io, usage)
    files = String[]
    jsonl = false
    coverage, temperature = 0.9, 1.0
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--coverage" && i < length(args)
            i += 1
            coverage = parse(Float64, args[i])
        elseif arg == "--temperature" && i < length(args)
            i += 1
            temperature = parse(Float64, args[i])
        elseif arg == "--jsonl"
            jsonl = true
        elseif !startswith(arg, "-")
            push!(files, arg)
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    length(files) in (0, 2) || throw(ArgumentError(usage))
    (; calibration, quality, sizes, ids) = evaluate(files...; coverage, temperature)
    jsonl && return write_predictions(io, ids, quality.results)
    println(io, (; source=isempty(files) ? :frozen_demo : :jsonl,
             calibration_count=calibration.count, requested_coverage=calibration.coverage,
             calibration.temperature, calibration.rank, calibration.threshold))
    println(io, (; quality.count, quality.hits, observed_coverage=quality.coverage,
             quality.mean_size, sizes_0_to_4=sizes, quality.empty_count,
             quality.singleton_count, quality.singleton_accuracy))
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUPredictionSets.main(ARGS)
end
