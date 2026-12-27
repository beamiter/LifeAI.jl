#!/usr/bin/env julia
# Choose an answer margin using the calibration split alone.
module MMLUMarginPolicy

using JSON3
import LifeAI
include("compare_mmlu_splits.jl")
using .MMLUSplitComparison: MMLUCalibration, Replay, question_groups

const DEFAULT_MAX_RISK = 0.25

function evaluate(calibration_path=nothing, evaluation_path=nothing; max_risk=DEFAULT_MAX_RISK)
    (; train, held_out, ids) = MMLUCalibration.split_inputs(calibration_path, evaluation_path)
    fit = LifeAI.fit_continuation_margin(train...; max_risk)
    evaluation = LifeAI.evaluate_continuation_margin(fit, held_out...)
    return (; fit, evaluation, ids)
end

function write_csv(io, fit)
    println(io, "min_margin,answered,correct,errors,answer_rate,risk,accuracy,selected")
    for p in fit.points
        selected = Int(p.min_margin == fit.min_margin)
        println(io, join((p.min_margin, p.answered, p.correct, p.errors,
                          p.answer_rate, p.risk, p.accuracy, selected), ','))
    end
end

function calibration_point(fit)
    isnothing(fit.min_margin) && return (; errors=0, answered=0, risk=nothing)
    return only(p for p in fit.points if p.min_margin == fit.min_margin)
end

function write_rotation(io, max_risk)
    items = Replay.frozen_items()
    groups = question_groups(items, 5)
    reports, targets = Replay.score_inputs(items)
    println(io, "group,min_margin,calibration_errors,calibration_answered," *
                "held_out_errors,held_out_answered,held_out_risk")
    for group in 0:4
        train = groups .== group
        test = .!train
        fit = LifeAI.fit_continuation_margin(reports[train], targets[train]; max_risk)
        p = calibration_point(fit)
        held = LifeAI.evaluate_continuation_margin(fit, reports[test], targets[test])
        println(io, join((group, something(fit.min_margin, ""), p.errors, p.answered,
                          held.errors, held.answered, something(held.risk, "")), ','))
    end
end

function write_predictions(io, ids, results)
    letters = LifeAI.MMLU_LETTERS
    for (id, row) in zip(ids, results)
        prediction = isnothing(row.best_index) ? nothing : letters[row.best_index]
        expected = letters[row.target_index]
        println(io, JSON3.write((; id, row.margin, row.reason, prediction, expected, row.correct)))
    end
end

function summary_report(io, fit, evaluation)
    println(io, "Maximum calibration risk $(fit.max_risk). Held-out risk may be higher.")
    if isnothing(fit.min_margin)
        println(io, "No qualifying margin. Answered 0/$(fit.count) calibration questions.")
    else
        point = calibration_point(fit)
        println(io, "Minimum margin $(fit.min_margin)")
        println(io, "Calibration answered $(point.answered)/$(fit.count), " *
                    "$(point.errors) errors, risk $(point.risk)")
    end
    (; count, answered, correct, errors, answer_rate, risk, accuracy) = evaluation
    println(io, "Held-out answered $answered/$count, answer rate $answer_rate, " *
                "$correct correct, $errors errors")
    println(io, "Among held-out answers, risk $(something(risk, "N/A")), " *
                "accuracy $(something(accuracy, "N/A"))")
end

include("mmlu_margin_report.jl")

function main(args; io=stdout)
    usage = "julia --project=. scripts/mmlu_margin_policy.jl " *
            "[CALIBRATION.jsonl EVALUATION.jsonl] [--max-risk R] [--csv | --jsonl | --html | --rotate]"
    if args in (["-h"], ["--help"])
        println(io, usage)
        println(io, "R limits the fraction of errors among calibration answers (default $DEFAULT_MAX_RISK).")
        println(io, "Use --csv for calibration thresholds or --jsonl for held-out predictions.")
        println(io, "Use --html for an offline report comparing the calibration and held-out results.")
        return println(io, "With no files, --rotate writes five overlapping held-out evaluations as CSV.")
    end
    files, format, max_risk = String[], :summary, nothing
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg == "--max-risk" && i < length(args) && isnothing(max_risk)
            i += 1
            max_risk = tryparse(Float64, args[i])
            !isnothing(max_risk) && 0 <= max_risk <= 1 ||
                throw(ArgumentError("--max-risk must be a number in [0, 1]"))
        elseif arg in ("--csv", "--jsonl", "--html", "--rotate") && format === :summary
            format = Symbol(arg[3:end])
        elseif !startswith(arg, "-")
            push!(files, arg)
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    max_risk = something(max_risk, DEFAULT_MAX_RISK)
    if format === :rotate
        isempty(files) || throw(ArgumentError("--rotate only accepts the built-in MMLU scores"))
        return write_rotation(io, max_risk)
    end
    length(files) in (0, 2) || throw(ArgumentError(usage))
    (; fit, evaluation, ids) = evaluate(files...; max_risk)
    format === :html && return write_html(io, fit, evaluation)
    format === :csv && return write_csv(io, fit)
    format === :jsonl && return write_predictions(io, ids, evaluation.results)
    return summary_report(io, fit, evaluation)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUMarginPolicy.main(ARGS)
end
