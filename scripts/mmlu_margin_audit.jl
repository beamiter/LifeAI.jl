#!/usr/bin/env julia
# Fit on one set, audit the fixed threshold on a second, then compare
# the original and audited policies on a third set of MMLU questions.
module MMLUMarginAudit

using JSON3
import LifeAI
include("compare_mmlu_splits.jl")
using .MMLUSplitComparison: MMLUCalibration, Replay, question_groups

function split_items(paths)
    if isempty(paths)
        items = Replay.frozen_items()
        groups = question_groups(items, 5)
        return items[groups .== 0], items[groups .== 1], items[groups .>= 2]
    end
    length(paths) == 3 || throw(ArgumentError("supply three files or none"))
    return map(path -> open(Replay.saved_items, path), paths)
end

function check_disjoint(parts)
    ids, hashes = Set{String}(), Set{String}()
    for items in parts
        for item in items
            id = item.id
            id == strip(id) && !(id in ids) ||
                throw(ArgumentError("invalid or duplicate question ID: $id"))
            push!(ids, id)
        end
        # Missing or repeated hashes reduce the size of this normalized set.
        digests = MMLUCalibration.prompt_hashes(items)
        length(digests) == length(items) && isdisjoint(hashes, digests) ||
            throw(ArgumentError("each question needs a unique prompt_sha256"))
        union!(hashes, digests)
    end
end

function evaluate(paths...; max_risk=0.25, confidence=0.95)
    parts = split_items(paths)
    check_disjoint(parts)
    train, review, test = parts
    fit = LifeAI.fit_continuation_margin(Replay.score_inputs(train)...; max_risk)
    audit = LifeAI.audit_continuation_margin(fit, Replay.score_inputs(review)...; confidence)
    held_out = Replay.score_inputs(test)
    baseline = LifeAI.evaluate_continuation_margin(fit, held_out...)
    evaluation = LifeAI.evaluate_continuation_margin(audit, held_out...)
    return (; fit, audit, baseline, evaluation, ids=[item.id for item in test])
end

function summary_fields(result)
    (; fit, audit, baseline, evaluation) = result
    policy = (; fit.count, fit.ranking, fit.max_risk, fit.min_margin)
    review = (; audit.confidence, audit.count, audit.answered, audit.errors,
               audit.risk, audit.upper_risk, audit.status, audit.passed)
    stats(q) = (; q.count, q.answered, q.correct, q.errors, q.answer_rate, q.risk, q.accuracy)
    return (; fit=policy, audit=review, baseline=stats(baseline), evaluation=stats(evaluation))
end

function write_predictions(io, result)
    letters = LifeAI.MMLU_LETTERS
    function decision(row)
        prediction = isnothing(row.best_index) ? nothing : letters[row.best_index]
        return (; prediction, row.reason, row.correct)
    end
    for (id, before, after) in zip(result.ids, result.baseline.results, result.evaluation.results)
        expected = letters[after.target_index]
        println(io, JSON3.write((; id, expected, after.margin, baseline=decision(before),
                                  evaluation=decision(after))))
    end
end

function write_summary(io, result)
    (; fit, audit, baseline, evaluation) = result
    show_value(x) = something(x, "N/A")
    println(io, "Calibration questions $(fit.count), minimum margin $(show_value(fit.min_margin)), " *
                "maximum risk $(fit.max_risk)")
    println(io, "Audit answered $(audit.answered)/$(audit.count), $(audit.errors) errors, " *
                "risk $(show_value(audit.risk))")
    println(io, "One-sided upper risk $(show_value(audit.upper_risk)) at confidence " *
                "$(audit.confidence), status $(audit.status)")
    for (name, q) in (("Baseline", baseline), ("Audited", evaluation))
        println(io, "$name held-out answers $(q.answered)/$(q.count), $(q.errors) errors, " *
                    "risk $(show_value(q.risk))")
    end
end

include("mmlu_margin_audit_report.jl")

function main(args; io=stdout)
    usage = "julia --project=. scripts/mmlu_margin_audit.jl " *
            "[CALIBRATION.jsonl AUDIT.jsonl TEST.jsonl] [--max-risk R] [--confidence C] " *
            "[--json | --jsonl | --html]"
    if args in (["-h"], ["--help"])
        println(io, usage)
        println(io, "Use three independent files with unique IDs and prompt_sha256 values, or the 40/40/120 demo.")
        println(io, "R sets the risk limit (default 0.25). C sets one-sided confidence (default 0.95).")
        println(io, "Use --json for aggregate statistics or --jsonl for held-out decisions.")
        return println(io, "Use --html for an offline report without question IDs.")
    end
    files, format, options = String[], :summary, (;)
    i = 1
    while i <= length(args)
        arg = args[i]
        if arg in ("--max-risk", "--confidence") && i < length(args)
            key = arg == "--max-risk" ? :max_risk : :confidence
            haskey(options, key) && throw(ArgumentError(usage))
            i += 1
            value = tryparse(Float64, args[i])
            !isnothing(value) && (key === :max_risk ? 0 <= value <= 1 : 0 < value < 1) ||
                throw(ArgumentError("expected 0 <= R <= 1 and 0 < C < 1"))
            options = (; options..., key => value)
        elseif arg in ("--json", "--jsonl", "--html") && format === :summary
            format = Symbol(arg[3:end])
        elseif !startswith(arg, "-")
            push!(files, arg)
        else
            throw(ArgumentError(usage))
        end
        i += 1
    end
    result = evaluate(files...; options...)
    format === :html && return write_html(io, result)
    format === :json && return println(io, JSON3.write(summary_fields(result)))
    format === :jsonl && return write_predictions(io, result)
    return write_summary(io, result)
end

end

if abspath(PROGRAM_FILE) == @__FILE__
    MMLUMarginAudit.main(ARGS)
end
