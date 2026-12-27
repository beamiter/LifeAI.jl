#!/usr/bin/env julia
# With no files, demonstrate a fixed split of the Chapter 37 reference.
# With two files, fit only on the first and report accuracy and losses on the second.
module MMLUCalibration

import LifeAI
include("evaluate_mmlu_scores.jl")

function demo_split()
    items = MMLUScoreReplay.frozen_items()
    # The last component is a zero-based question number within a subject.
    # Select five of each subject's 25 questions, independently of file order.
    chosen = map(item -> parse(Int, last(split(item.id, '/'))) % 5 == 0, items)
    return items[chosen], items[.!chosen]
end

function prompt_hashes(items)
    hashes = Set{String}()
    for item in items
        digest = item.prompt_sha256
        isnothing(digest) && continue
        digest isa AbstractString && ncodeunits(digest) == 64 && all(isxdigit, digest) ||
            throw(ArgumentError("invalid prompt_sha256 for $(item.id)"))
        push!(hashes, lowercase(digest))
    end
    return hashes
end

function split_inputs(calibration_path=nothing, evaluation_path=nothing)
    calibration, evaluation = if isnothing(calibration_path) && isnothing(evaluation_path)
        demo_split()
    elseif !isnothing(calibration_path) && !isnothing(evaluation_path)
        open(MMLUScoreReplay.saved_items, calibration_path),
            open(MMLUScoreReplay.saved_items, evaluation_path)
    else
        throw(ArgumentError("supply both calibration and evaluation files"))
    end
    ids = Set(item.id for item in calibration)
    any(item -> item.id in ids, evaluation) &&
        throw(ArgumentError("calibration and evaluation share a question ID"))
    isdisjoint(prompt_hashes(calibration), prompt_hashes(evaluation)) ||
        throw(ArgumentError("calibration and evaluation share a prompt hash"))

    return (; train=MMLUScoreReplay.score_inputs(calibration),
            held_out=MMLUScoreReplay.score_inputs(evaluation), ids=[item.id for item in evaluation])
end

function calibrate(calibration_path=nothing, evaluation_path=nothing; kwargs...)
    (; train, held_out) = split_inputs(calibration_path, evaluation_path)
    fit = LifeAI.fit_continuation_temperature(train...; kwargs...)
    reports, targets = held_out
    baseline = LifeAI.evaluate_continuations(reports, targets)
    calibrated = LifeAI.evaluate_continuations(reports, targets; temperature=fit.temperature)
    return (; fit, baseline, calibrated)
end

function main(args)
    usage = "julia --project=. scripts/calibrate_mmlu_scores.jl " *
        "[CALIBRATION.jsonl EVALUATION.jsonl] [--metric nll|brier] [--temperatures 0.5,1,2,4]"
    args in (["-h"], ["--help"]) && return println(usage)
    files, options = String[], (;)
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--metric" && i < length(args)
            i += 1
            args[i] in ("nll", "brier") || throw(ArgumentError(usage))
            options = (; options..., metric=Symbol(args[i]))
        elseif arg == "--temperatures" && i < length(args)
            i += 1
            options = (; options..., temperatures=parse.(Float64, split(args[i], ',')))
        elseif !startswith(arg, "-")
            push!(files, arg)
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    length(files) in (0, 2) || throw(ArgumentError(usage))
    (; fit, baseline, calibrated) = calibrate(files...; options...)
    println((; source=isempty(files) ? :frozen_demo : :jsonl,
             calibration_count=fit.count, fit.metric, fit.temperature, fit.trials))
    for (stage, q) in ((:baseline, baseline), (:calibrated, calibrated))
        println((; stage, q.temperature, q.count, q.correct, q.accuracy, q.mean_nll, q.mean_brier))
    end
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUCalibration.main(ARGS)
end
